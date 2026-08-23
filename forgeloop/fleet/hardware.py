"""Fleet hardware profiler — what this machine ACTUALLY is, and nothing it might be.

Every later stage of ``forgeloop/fleet`` (what fits, which quant, how many layers on the GPU, which
runtime, what context length) is a function of the numbers produced here. That makes this module's
failure mode asymmetric and worth designing around: an under-reported machine costs the user some
speed, while an over-reported machine produces a configuration that OOMs on launch or thrashes to
disk. So the rule enforced everywhere below is **unknown is a value, not a placeholder**. A field we
could not observe stays at its neutral default (``0``, ``""``, ``None``, ``"unknown"``) and the
planner is required to branch on that; nothing here fills a gap with a plausible guess.

**How detection is structured, and why it is testable.** Every OS-specific fact reaches us as the
text output of some tool — ``nvidia-smi``, ``lscpu``, ``rocm-smi``, PowerShell CIM, ``sysctl``,
``diskutil``. So the module is split in two halves that never blur:

* thin ``_detect_*`` collectors, which decide WHICH command to run on WHICH platform and hand the
  text off. They are the only code that touches the world.
* pure ``_parse_*(text) -> ...`` functions, which contain all the actual logic and have no I/O, no
  platform checks and no clock.

Every subprocess call goes through an injectable ``runner(cmd, timeout) -> str``. Passing a fake
runner replaces the entire outside world, which is what lets the test-suite drive a Linux+ROCm
machine, an Apple M-series laptop and a dual-3090 box from a Windows CI runner with no GPU at all,
hermetically and in milliseconds. The default runner swallows ``FileNotFoundError`` and
``TimeoutExpired`` into ``""`` — a missing tool means "zero of those devices", never a traceback.
One documented consequence: when a custom runner is injected, the in-process NVML path is skipped,
because a fake runner must be able to fully determine what :func:`detect` sees. Reads of ``/proc``,
``/sys`` and the OS's own memory/disk-status calls still happen; those report only the host's own
capacity, which no test asserts exact values for.

**ISA flags: observed only.** ``CpuInfo.flags`` may contain a flag only if a platform mechanism
actually reported it. On Linux that is ``/proc/cpuinfo``'s ``flags``/``Features`` line, on macOS the
``hw.optional.*`` sysctl tree, on Windows ``IsProcessorFeaturePresent`` via ctypes. Windows exposes
no general flag list, so when even that probe is unavailable we fall back to
:func:`_infer_x86_flags_from_model`, a deliberately tiny table covering only families where a
feature is architecturally universal (all AMD Zen have AVX2; all Intel Core from Haswell/4th gen
have AVX2). That fallback is an INFERENCE and is documented as such at its definition — it never
claims AVX-512, AMX, or anything else whose presence varies within a family. **Absent flags mean
"not observed", not "not present"**, and the ISA tier derived from them (``CpuInfo.isa_tier``) is
therefore a floor: a machine may be capable of more than we could see, never less.

**What is estimated rather than measured, stated plainly.**

* Apple unified memory. macOS reports no "VRAM" for Apple Silicon because there is none — the GPU
  addresses system RAM through a wired budget that macOS sets (and that ``iogpu.wired_limit_mb``
  can change). We therefore publish ``vram_total_bytes = APPLE_UNIFIED_VRAM_FRACTION x RAM``, a
  documented conservative PRIOR, set ``unified_memory=True`` so no caller sums VRAM and RAM as
  independent pools, and write the derivation into ``GpuInfo.notes`` so it survives serialization.
* DDR speed and channel count come from what the firmware told the OS (SMBIOS via
  ``Win32_PhysicalMemory`` or ``dmidecode``). They are spec-sheet claims, kept in ``speed_mhz`` /
  ``channels`` and never mixed with the ``measured_*`` fields. ``dmidecode`` is attempted exactly
  once, without ``sudo``, and its permission failure is a normal outcome — the fleet never prompts
  for privilege.
* ``vram_available_bytes`` is a snapshot that a browser tab can invalidate a second later; that is
  why ``HardwareProfile.fingerprint()`` excludes it.
* Micro-benchmarks (``quick=False``) come from :mod:`forgeloop.fleet.bandwidth`, which is loud about
  its own limits: without numpy the RAM figure is a FLOOR, and that caveat is copied into
  ``MemoryInfo.notes`` rather than left in a docstring the JSON reader will never see.

**Cost.** ``detect(quick=True)`` is a handful of short-lived subprocesses. On Linux and macOS that
is tens of milliseconds. On Windows it is several seconds (5.6 s on the development laptop, of which
about 2 s is PowerShell interpreter startup and the rest is CIM), because CIM is the only
vendor-neutral hardware API the platform offers. All three Windows CIM queries are therefore
deliberately fused into ONE invocation (see :func:`_windows_cim_script`) — three separate ones
measured 18.7 s, nearly all of it startup — and the storage query goes to the CIM namespace
directly rather than through the ``Get-PhysicalDisk`` cmdlet, whose module autoload alone cost 5 s.
Callers are expected to cache the profile (its ``fingerprint()`` is the cache key) rather than
re-detect per command. ``detect(quick=False)`` adds roughly a second of benchmarks on top, plus a
one-off numpy import if numpy is installed.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet import bandwidth
from forgeloop.fleet.bandwidth import Runner as _BandwidthRunner
from forgeloop.fleet.types import (
    CpuInfo,
    GpuInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, KIB, MIB, probe_spawn_kwargs

PathLike = Union[str, "os.PathLike[str]", Path]

#: argv + timeout -> stdout text (``""`` when the tool could not be run). Re-exported from
#: :mod:`forgeloop.fleet.bandwidth` rather than re-declared: the two modules pass the SAME
#: callables to each other (``detect`` hands its runner to the bandwidth probes), so two
#: independent spellings of the signature would let them drift apart without a type error.
Runner = _BandwidthRunner

# --------------------------------------------------------------------------------------------
# Timeouts. Detection runs on the CLI's critical path, so every probe is short and a hung tool is
# treated exactly like a missing one. PowerShell gets more because it pays interpreter startup
# before it even parses the query.
# --------------------------------------------------------------------------------------------
DEFAULT_TIMEOUT_S: float = 4.0
POWERSHELL_TIMEOUT_S: float = 10.0

# The one deliberate exception to "a hung tool is a missing tool": the Windows CIM bundle gets a
# second, longer attempt when the first comes back without a processor section. See
# :func:`_windows_bundle` for why that particular miss is worth paying for twice.
POWERSHELL_RETRY_TIMEOUT_S: float = 30.0

# The fraction of unified system RAM we publish as "VRAM" on Apple Silicon.
#
# This is a PRIOR, not a measurement, and it is the only place in this module where a number is
# invented. Justification: macOS gives Metal a wired memory budget rather than a partition, and
# `recommendedMaxWorkingSetSize` on shipping Apple Silicon lands roughly between 60% and 75% of
# installed RAM depending on the model and OS version (raiseable with `sysctl iogpu.wired_limit_mb`).
# We take the conservative end so a plan built from this figure fits on every M-series machine
# rather than only the generous ones. Every GpuInfo produced this way carries the derivation in
# `notes`, and `unified_memory=True` warns callers not to add this to system RAM.
APPLE_UNIFIED_VRAM_FRACTION: float = 0.70

# SMBIOS "Memory Type" codes (SMBIOS spec 7.18.2), as reported by Win32_PhysicalMemory and
# dmidecode. Only the ones a machine running an LLM might plausibly have.
_SMBIOS_MEMORY_TYPES: Dict[int, str] = {
    20: "ddr", 21: "ddr2", 24: "ddr3", 26: "ddr4", 27: "lpddr", 28: "lpddr2", 29: "lpddr3",
    30: "lpddr4", 32: "hbm", 33: "hbm2", 34: "ddr5", 35: "lpddr5", 36: "hbm3",
}

# Windows PF_* processor-feature ordinals (winnt.h) -> the lowercase flag name this repo uses.
# These are the ONLY x86 features Windows will confirm; everything else is unobservable there.
_WINDOWS_PROCESSOR_FEATURES: Dict[int, str] = {
    3: "mmx", 6: "sse", 10: "sse2", 13: "sse3", 36: "ssse3", 37: "sse4_1", 38: "sse4_2",
    39: "avx", 40: "avx2", 41: "avx512f", 19: "neon", 29: "asimd",
}

# Values these tools print to mean "I do not know" / "not supported on this device".
_MISSING_TOKENS = {"", "n/a", "[n/a]", "[not supported]", "not supported", "[unknown]", "unknown",
                   "null", "none", "[insufficient permissions]"}


# =============================================================================================
# The injection point: the runner
# =============================================================================================
def default_runner(cmd: Sequence[str], timeout: float = DEFAULT_TIMEOUT_S) -> str:
    """Run ``cmd``, return its stdout, and turn every failure into ``""``.

    The contract is deliberately blunt: **no exception ever escapes**. A missing binary
    (``FileNotFoundError``), a hung driver (``TimeoutExpired``), a permission denial, a non-zero
    exit — all of them mean "this tool told us nothing", which downstream reads as zero GPUs or an
    unknown field. That is the correct interpretation and it keeps a machine without CUDA from
    turning a hardware probe into a traceback.

    ``check=False`` because several of these tools exit non-zero while still printing usable data
    on stdout (``rocm-smi`` on a partially-supported card, ``lscpu`` inside a container), so we
    return stdout regardless of the exit status and let the pure parsers reject nonsense. stderr is
    discarded rather than merged, so a warning line can never be mistaken for data.

    Spawn policy (``stdin=DEVNULL``, and ``CREATE_NO_WINDOW`` on Windows so a background probe
    does not flash a console window at someone running the CLI from a GUI terminal) comes from
    :func:`forgeloop.fleet.util.probe_spawn_kwargs`, which is shared with the benchmark's VRAM
    sampler and the runtime probe so all three behave identically."""
    try:
        proc = subprocess.run(
            list(cmd),
            timeout=max(0.1, float(timeout)),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **probe_spawn_kwargs(),
        )
    except (FileNotFoundError, NotADirectoryError, PermissionError, OSError,
            subprocess.TimeoutExpired, subprocess.SubprocessError, ValueError):
        return ""
    return proc.stdout or ""


def _powershell(runner: Runner, script: str, timeout: float = POWERSHELL_TIMEOUT_S) -> str:
    """Run a PowerShell snippet and return stdout, trying ``powershell`` then ``pwsh``.

    ``-NoProfile`` matters for more than speed: a user profile can print banners that would land in
    the middle of our JSON. ``-NonInteractive`` guarantees a prompt can never block detection."""
    for exe in ("powershell", "pwsh"):
        out = runner([exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout)
        if out.strip():
            return out
    return ""


def _windows_cim_script(drive: str) -> str:
    """The ONE PowerShell script Windows detection runs, as text (pure: no I/O, easy to eyeball).

    Windows has no cheap hardware API, only CIM, and every PowerShell invocation pays ~2 s of
    interpreter startup before it parses a single character. Three separate queries therefore cost
    more in startup than in work, so processor, memory modules and the weights volume are collected
    in one process and returned as one JSON object with three sections.

    The storage half deliberately queries ``root/Microsoft/Windows/Storage`` through
    ``Get-CimInstance`` rather than through the ``Get-PhysicalDisk`` / ``Get-Partition`` cmdlets
    that wrap it. Same provider, same data — but the cmdlets live in a CDXML module whose autoload
    measured 5-6 s on the development machine versus 0.5 s for the direct CIM call. ``MediaType``
    and ``BusType`` come back as their raw ordinals this way, which :func:`_parse_windows_volume_json`
    already handles alongside the friendly strings.

    ``$ErrorActionPreference='SilentlyContinue'`` matters: on a machine without the Storage provider
    (Server Core, some VMs) the storage lines must leave ``volume`` null instead of writing an error
    record into stdout where the JSON belongs. ``drive`` is a single validated letter or ``""`` —
    see the call site for why nothing else may ever be interpolated here."""
    return (
        "$ErrorActionPreference='SilentlyContinue';"
        "$cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,"
        "NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize,Architecture);"
        "$mem = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,"
        "ConfiguredClockSpeed,SMBIOSMemoryType,DeviceLocator,BankLabel);"
        "$vol = $null;"
        + (
            (
                f"$n = (Get-CimInstance -Namespace root/Microsoft/Windows/Storage "
                f"-ClassName MSFT_Partition | Where-Object {{ $_.DriveLetter -eq '{drive}' }} "
                f"| Select-Object -First 1).DiskNumber;"
                f"$pd = Get-CimInstance -Namespace root/Microsoft/Windows/Storage "
                f"-ClassName MSFT_PhysicalDisk | Where-Object "
                f"{{ [string]$_.DeviceId -eq [string]$n }} | Select-Object -First 1;"
                f"$ld = Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='{drive}:'\";"
                f"$vol = [pscustomobject]@{{ MediaType = \"$($pd.MediaType)\"; "
                f"BusType = \"$($pd.BusType)\"; FileSystem = \"$($ld.FileSystem)\" }};"
            )
            if drive else ""
        )
        + "[pscustomobject]@{ processor = $cpu; memory = $mem; volume = $vol } "
          "| ConvertTo-Json -Depth 4 -Compress"
    )


def _split_windows_bundle(text: str) -> Dict[str, str]:
    """Split the bundle's JSON into ``{"processor": <json text>, "memory": ..., "volume": ...}``.

    Each section is re-serialized to TEXT so that the ``_parse_*_json`` functions keep taking
    exactly what the equivalent standalone command would have printed. That is worth one redundant
    ``json.dumps``: the parsers stay testable against real single-command output pasted from a real
    machine, which is the property that makes the fixtures in the test suite trustworthy."""
    payload = _json_object(text)
    out: Dict[str, str] = {}
    for section in ("processor", "memory", "volume"):
        value = payload.get(section)
        out[section] = "" if value is None else json.dumps(value)
    return out


def _windows_bundle(runner: Runner, drive: str) -> Dict[str, str]:
    """Run the bundled CIM query, retrying ONCE at a longer timeout if the processor section is empty.

    This is the module's only retry, and it exists because this particular miss is not cosmetic.
    An empty ``processor`` section drops ``cpu.model`` to ``platform.processor()``'s raw
    ``"Intel64 Family 6 Model 165 Stepping 2, GenuineIntel"`` and ``physical_cores`` to 0 — and both
    of those feed :meth:`HardwareProfile.fingerprint`. A degraded probe therefore does not merely
    print a worse name: it reports a DIFFERENT MACHINE. The tuned config saved under the healthy
    fingerprint is never found again, so the box silently re-benchmarks instead of reusing minutes
    of measurement, and the local benchmark history splits across two ids for one computer.

    Observed on the development machine (i7-10750H): the query costs ~3.3 s idle and comfortably
    fits ``POWERSHELL_TIMEOUT_S``, but exceeded it while a full test run saturated all twelve
    threads. Detection runs on the CLI's critical path precisely when the machine is busy, so the
    fast path keeps its short bound and only a machine that already failed it pays again.

    The retry is bounded (once, never a loop), is skipped entirely when the first attempt worked,
    and still degrades to the generic path if the second attempt also comes back empty — the
    contract that hardware detection never raises is unchanged. The ``memory`` and ``volume``
    sections deliberately do NOT trigger a retry: an absent DDR speed or disk media type costs a
    field, not the machine's identity."""
    script = _windows_cim_script(drive)
    bundle = _split_windows_bundle(_powershell(runner, script))
    if bundle.get("processor"):
        return bundle
    retried = _split_windows_bundle(
        _powershell(runner, script, timeout=POWERSHELL_RETRY_TIMEOUT_S))
    # Keep whichever sections either attempt managed to fill: the slow attempt may have lost a race
    # the fast one won, and a half-filled bundle beats discarding real data on principle.
    return {key: retried.get(key) or bundle.get(key, "") for key in ("processor", "memory", "volume")}


def _windows_drive_letter(path: Optional[PathLike]) -> str:
    """The bare drive letter for ``path`` (``"C"``), or ``""`` if it does not have one.

    Only a single ``[A-Z]`` ever passes this gate. The path can originate in ``FORGELOOP_HOME``,
    i.e. from the environment, and it is interpolated into a PowerShell script; a UNC share
    (``\\\\server\\share``) or anything with punctuation in it therefore yields ``""`` and the
    device class stays ``"unknown"``. A hardware probe is not worth a command-injection surface."""
    if path is None:
        return ""
    drive = _safe(lambda: os.path.splitdrive(str(Path(path).resolve()))[0].rstrip(":").upper(), "")
    return drive if re.fullmatch(r"[A-Z]", drive or "") else ""


def _read_text(path: PathLike) -> str:
    """Read a text file, returning ``""`` for anything that goes wrong.

    ``/proc`` and ``/sys`` entries can vanish, refuse permission, or (on exotic kernels) return
    EINVAL mid-read. None of those are worth failing detection over."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return ""


def _safe(fn: Callable[[], Any], default: Any) -> Any:
    """Call ``fn``; on ANY ordinary exception return ``default``.

    Detection is a best-effort scan of a hostile, heterogeneous world: a malformed CIM payload, a
    ``rocm-smi`` that prints a Python traceback of its own, a ``/sys`` tree with unexpected shape.
    The profiler's job is to come back with a partial answer, so each collector is wrapped and a
    failure degrades to the neutral default. ``BaseException`` is NOT caught — Ctrl-C must still
    interrupt."""
    try:
        return fn()
    except Exception:
        return default


def _missing(token: Optional[str]) -> bool:
    """True when a tool's field value means "unknown" rather than a value."""
    return (token or "").strip().lower() in _MISSING_TOKENS


def _to_int(token: Any, default: int = 0) -> int:
    """Best-effort integer from a tool's field ("24564", " 4 ", 24564, "[N/A]" -> default)."""
    if isinstance(token, bool):
        return default
    if isinstance(token, int):
        return token
    if isinstance(token, float):
        return int(token)
    text = str(token or "").strip()
    if _missing(text):
        return default
    match = re.search(r"-?\d+", text.replace(",", ""))
    return int(match.group(0)) if match else default


def _to_float(token: Any, default: float = 0.0) -> float:
    """Best-effort float from a tool's field; ``default`` when the field means "unknown"."""
    if isinstance(token, bool):
        return default
    if isinstance(token, (int, float)):
        return float(token)
    text = str(token or "").strip()
    if _missing(text):
        return default
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group(0)) if match else default


def _parse_size_label(text: str, default: int = 0) -> int:
    """Parse a size written the way CLI tools write it: ``"8 MiB"``, ``"512K"``, ``"12288 KB"``.

    Both IEC (``MiB``) and the ambiguous JEDEC-ish (``MB``, bare ``M``) spellings are read as BINARY
    multiples, because every tool that emits this shape (``lscpu``, ``/proc/cpuinfo``, ``dmidecode``,
    WMI) means 1024-based units when it prints them. A bare number with no unit is bytes."""
    s = (text or "").strip()
    if not s:
        return default
    match = re.search(r"(\d+(?:\.\d+)?)\s*([KMGT])?i?B?\b", s, re.IGNORECASE)
    if not match:
        return default
    value = float(match.group(1))
    unit = (match.group(2) or "").upper()
    factor = {"": 1, "K": KIB, "M": MIB, "G": GIB, "T": GIB * 1024}[unit]
    return int(value * factor)


def _json_records(text: str) -> List[Dict[str, Any]]:
    """Decode JSON that may be a single object or a list of them, into a list of dicts.

    PowerShell's ``ConvertTo-Json`` emits a bare object for one result and an array for several, so
    every CIM parser needs this normalization. Invalid JSON yields ``[]`` — a tool that printed an
    error message where we expected JSON told us nothing."""
    body = (text or "").strip()
    if not body:
        return []
    try:
        data = json.loads(body)
    except ValueError:
        return []
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    return []


def _get_ci(record: Dict[str, Any], *names: str) -> Any:
    """Case-insensitive multi-name lookup in a tool's record.

    ``rocm-smi`` renames its keys between releases (``"Card series"`` vs ``"Card Series"`` vs
    ``"Card SKU"``), and CIM capitalization differs between PowerShell versions. Rather than pin one
    spelling and silently lose the field on the next release, every accessor accepts the aliases it
    knows about, case-insensitively."""
    lowered = {str(k).strip().lower(): v for k, v in record.items()}
    for name in names:
        value = lowered.get(name.strip().lower())
        if value is not None:
            return value
    return None


# =============================================================================================
# CPU — pure parsers
# =============================================================================================
def _parse_proc_cpuinfo(text: str) -> CpuInfo:
    """Parse Linux ``/proc/cpuinfo``.

    Core counting is the subtle part. ``logical_cores`` is the number of ``processor:`` blocks.
    ``physical_cores`` is the count of DISTINCT ``(physical id, core id)`` pairs, which is correct
    across SMT and multi-socket alike; only when the kernel omits those fields (containers, ARM,
    some VMs) do we fall back to ``cpu cores`` x socket count, and failing that to the logical
    count. Getting this wrong in the optimistic direction would set llama.cpp's thread count to the
    SMT count, which measurably hurts throughput on memory-bound decode.

    ``flags`` comes from the x86 ``flags:`` line or the ARM ``Features:`` line, lowercased. Nothing
    is inferred here — this file is an observation.

    Two fields are less than they look, and are labelled here so nobody has to rediscover it.
    ``cpu MHz`` is a SPOT READING of the current clock of each core, not a rated base frequency; we
    keep the highest one seen in ``base_mhz`` because it is the only clock this file publishes, and
    on a machine that is busy or thermally limited it will read low. ``cache size`` is the
    last-level cache (see the branch below), not the L2 its position in the file suggests."""
    cpu = CpuInfo(arch=platform.machine())
    logical = 0
    core_ids: set[Tuple[str, str]] = set()
    physical_ids: set[str] = set()
    cores_per_socket = 0
    current_physical = ""
    current_core = ""
    max_mhz = 0.0
    fallback_model = ""
    for raw in (text or "").splitlines():
        if ":" not in raw:
            if raw.strip() == "":
                if current_physical or current_core:
                    core_ids.add((current_physical, current_core))
                current_physical = current_core = ""
            continue
        key, _, value = raw.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if key == "processor":
            logical += 1
        elif key == "model name":
            cpu.model = cpu.model or value
        elif key in ("hardware", "model") and not value.isdigit():
            # x86 spells the CPU's *numeric* model id "model", while ARM boards spell the board's
            # NAME "Model"/"Hardware". Taking a bare integer as the model string would leave
            # `model="165"` on every Intel machine, which then poisons the hardware fingerprint.
            fallback_model = fallback_model or value
        elif key == "vendor_id":
            cpu.vendor = value
        elif key == "cpu mhz":
            max_mhz = max(max_mhz, _to_float(value))
        elif key == "cache size":
            # "cache size" is the LAST-LEVEL cache, which on every modern x86 part is L3 — putting
            # it in l2_bytes would tell the planner this machine has a 12 MB L2. On pre-Nehalem
            # parts with no L3 it really is the L2, and we accept being wrong about those rather
            # than being wrong about everything made since 2008. lscpu supplies the true L2.
            cpu.l3_bytes = cpu.l3_bytes or _parse_size_label(value)
        elif key == "physical id":
            current_physical = value
            physical_ids.add(value)
        elif key == "core id":
            current_core = value
        elif key == "cpu cores":
            cores_per_socket = max(cores_per_socket, _to_int(value))
        elif key in ("flags", "features"):
            cpu.flags |= {f.strip().lower() for f in value.split() if f.strip()}
    if current_physical or current_core:
        core_ids.add((current_physical, current_core))

    cpu.model = cpu.model or fallback_model
    cpu.logical_cores = logical
    if core_ids:
        cpu.physical_cores = len(core_ids)
    elif cores_per_socket:
        cpu.physical_cores = cores_per_socket * max(1, len(physical_ids))
    else:
        cpu.physical_cores = logical
    cpu.base_mhz = cpu.base_mhz or max_mhz
    return cpu


def _parse_lscpu(text: str) -> CpuInfo:
    """Parse ``lscpu``'s default ``key: value`` output into whatever it happens to tell us.

    Used to FILL GAPS left by ``/proc/cpuinfo`` (cache sizes, max clock, NUMA nodes, a clean
    architecture string), never to override it: ``/proc/cpuinfo`` is the kernel's own report while
    ``lscpu`` is a formatter on top of it whose labels move between util-linux versions. Only fields
    it names explicitly are set, so a missing label leaves a zero rather than a wrong value.

    Note ``lscpu`` under a cgroup CPU quota still reports the HOST's core counts; that is the
    kernel's view and we pass it through unchanged, because a container's quota is enforced by the
    scheduler and is not visible here. As in ``/proc/cpuinfo``, ``CPU MHz`` is a spot reading of the
    current clock and lands in ``base_mhz``; only ``CPU max MHz`` is a rated figure, and it is the
    only one allowed into ``max_mhz``."""
    cpu = CpuInfo()
    for raw in (text or "").splitlines():
        if ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if not value:
            continue
        if key == "architecture":
            cpu.arch = value
        elif key in ("vendor id", "vendor"):
            cpu.vendor = value
        elif key == "model name":
            cpu.model = value
        elif key == "cpu(s)":
            cpu.logical_cores = _to_int(value)
        elif key == "cpu max mhz":
            cpu.max_mhz = _to_float(value)
        elif key in ("cpu mhz", "cpu min mhz"):
            if key == "cpu mhz":
                cpu.base_mhz = _to_float(value)
        elif key == "l2 cache":
            cpu.l2_bytes = _parse_size_label(value)
        elif key == "l3 cache":
            cpu.l3_bytes = _parse_size_label(value)
        elif key == "numa node(s)":
            cpu.numa_nodes = max(1, _to_int(value, 1))
        elif key == "flags":
            cpu.flags |= {f.strip().lower() for f in value.split() if f.strip()}
    # Threads-per-core x cores-per-socket x sockets is lscpu's own decomposition; use it for the
    # physical count when present, since it survives the cases /proc/cpuinfo omits core ids.
    kv = {k.strip().lower(): v.strip() for k, _, v in
          (line.partition(":") for line in (text or "").splitlines()) if k.strip()}
    cores_per_socket = _to_int(kv.get("core(s) per socket", ""))
    sockets = _to_int(kv.get("socket(s)", ""))
    if cores_per_socket and sockets:
        cpu.physical_cores = cores_per_socket * sockets
    return cpu


def _parse_win32_processor_json(text: str) -> CpuInfo:
    """Parse ``Get-CimInstance Win32_Processor | ConvertTo-Json`` output.

    Multi-socket machines produce an array; core and thread counts are SUMMED across sockets while
    the model name comes from the first entry (identical in every real dual-socket configuration).
    Cache sizes arrive in KB and are converted. ``MaxClockSpeed`` is the firmware's rated boost
    ceiling, not an observed frequency, so it lands in ``max_mhz`` and never in ``base_mhz``.

    WMI's ``Architecture`` ordinal (9 = x64, 12 = ARM64, 0 = x86) is the only architecture Windows
    exposes here and is mapped to the same strings the other platforms report."""
    records = _json_records(text)
    if not records:
        return CpuInfo()
    cpu = CpuInfo()
    arch_map = {0: "x86", 5: "arm", 9: "x86_64", 12: "arm64"}
    for record in records:
        cpu.model = cpu.model or str(_get_ci(record, "Name") or "").strip()
        cpu.vendor = cpu.vendor or str(_get_ci(record, "Manufacturer") or "").strip()
        cpu.physical_cores += _to_int(_get_ci(record, "NumberOfCores"))
        cpu.logical_cores += _to_int(_get_ci(record, "NumberOfLogicalProcessors"))
        cpu.max_mhz = max(cpu.max_mhz, _to_float(_get_ci(record, "MaxClockSpeed")))
        cpu.l2_bytes += _to_int(_get_ci(record, "L2CacheSize")) * KIB
        cpu.l3_bytes += _to_int(_get_ci(record, "L3CacheSize")) * KIB
        if not cpu.arch:
            cpu.arch = arch_map.get(_to_int(_get_ci(record, "Architecture"), -1), "")
    if not cpu.arch:
        cpu.arch = platform.machine()
    return cpu


def _parse_sysctl_kv(text: str) -> Dict[str, str]:
    """Parse ``sysctl`` key/value output into a dict.

    Accepts both separators in the wild: macOS prints ``key: value`` and Linux's ``sysctl`` prints
    ``key = value``. Keys requested but unavailable are written to stderr by the tool and simply do
    not appear here, which is exactly the "absent means unknown" shape the rest of the module wants."""
    out: Dict[str, str] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if ": " in line:
            key, _, value = line.partition(": ")
        elif " = " in line:
            key, _, value = line.partition(" = ")
        elif ":" in line:
            key, _, value = line.partition(":")
        else:
            continue
        key = key.strip()
        if key:
            out[key] = value.strip()
    return out


def _parse_sysctl_cpu_flags(text: str) -> set[str]:
    """Derive ISA flags from the macOS ``hw.optional.*`` sysctl tree.

    Apple's naming is two-worlded: Intel Macs advertise ``hw.optional.avx2_0``, ``hw.optional.avx512f``
    and friends, while Apple Silicon advertises ``hw.optional.arm.FEAT_*`` plus ``hw.optional.neon``.
    Only entries whose value is ``1`` count, so a key present-but-zero correctly yields nothing.
    Names are normalized to this repo's lowercase convention (``FEAT_DotProd`` -> ``dotprod``,
    ``avx2_0`` -> ``avx2``) so ``CpuInfo.isa_tier`` sees the same vocabulary on every platform."""
    flags: set[str] = set()
    for key, value in _parse_sysctl_kv(text).items():
        if not key.lower().startswith("hw.optional."):
            continue
        if _to_int(value) != 1:
            continue
        leaf = key.split(".", 2)[-1]
        leaf = leaf.replace("arm.", "")
        name = leaf.lower()
        if name.startswith("feat_"):
            name = name[len("feat_"):]
        name = re.sub(r"_\d+$", "", name)  # avx2_0 -> avx2, avx1_0 -> avx1
        if name == "avx1":
            name = "avx"
        if name:
            flags.add(name)
    if "neon" in flags:
        flags.add("asimd")
    return flags


def _infer_x86_flags_from_model(model: str) -> set[str]:
    """LAST-RESORT inference of AVX/AVX2 from an x86 CPU model string. Returns at most those two.

    This is the one place in the module that reports a flag it did not observe, and it exists only
    because Windows offers no flag list at all and the ctypes probe can be unavailable (a locked-down
    host, a non-CPython runtime). It is kept deliberately small and covers only families where the
    feature is ARCHITECTURALLY UNIVERSAL, so the inference cannot be wrong for a member of the
    family:

    * Every AMD Zen core (Ryzen, Threadripper, EPYC) has AVX and AVX2 — Zen 1 (2017) onward.
    * Every Intel Core i3/i5/i7/i9 of 4th generation or later (Haswell, 2013) has AVX and AVX2.
      The generation is read from the model number, and 3rd-gen-and-earlier parts get AVX only.
    * Intel Xeon, Atom, Celeron, Pentium and everything unrecognized get NOTHING, because AVX2
      presence genuinely varies within those families.

    It never claims AVX-512 or AMX: those vary by SKU and by fused-off silicon within a single
    generation, so no model-string rule can be sound. Callers must treat the result as a floor."""
    text = (model or "").lower()
    if not text:
        return set()
    if any(token in text for token in ("ryzen", "threadripper", "epyc")):
        return {"avx", "avx2"}
    match = re.search(r"\bi[3579][- ](\d{4,5})", text)
    if match and "core" in text:
        digits = match.group(1)
        generation = int(digits[:-3]) if len(digits) >= 4 else 0
        if generation >= 4:
            return {"avx", "avx2"}
        if generation >= 2:
            return {"avx"}
    return set()


def _windows_isa_flags(probe: Optional[Callable[[int], bool]] = None) -> set[str]:
    """Observed x86/ARM ISA flags on Windows via ``IsProcessorFeaturePresent``.

    Windows has no ``/proc/cpuinfo``. What it does have is a kernel predicate answering "is feature
    N usable", which is a stronger statement than CPUID: it is true only if the CPU has the feature
    AND the OS enabled the state needed to use it (XSAVE for AVX, for example). That makes these
    the most decision-relevant flags available on the platform — a runtime built for AVX-512 on a
    machine where the OS never enables it would fault, and this probe says so.

    ``probe`` is injectable purely for testing; the default binds ``kernel32``. If the binding
    fails (non-Windows, restricted host, alternate Python runtime) the result is an EMPTY set, and
    the caller falls back to :func:`_infer_x86_flags_from_model`."""
    if probe is None:
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            return set()
        raw = kernel32.IsProcessorFeaturePresent
        raw.argtypes = [ctypes.c_uint32]
        raw.restype = ctypes.c_int

        def probe(ordinal: int) -> bool:  # noqa: E306 - local binding of the default probe
            return bool(raw(ctypes.c_uint32(ordinal)))

    flags: set[str] = set()
    for ordinal, name in _WINDOWS_PROCESSOR_FEATURES.items():
        try:
            if probe(ordinal):
                flags.add(name)
        except Exception:
            continue
    if "asimd" in flags or "neon" in flags:
        flags |= {"neon", "asimd"}
    return flags


def _merge_cpu(base: CpuInfo, extra: CpuInfo) -> CpuInfo:
    """Fill empty fields of ``base`` from ``extra``; union the flags; keep the larger NUMA count.

    Fill-don't-override, because the collectors are ordered by trustworthiness: the kernel's own
    report first, a formatter or a firmware table second. ``numa_nodes`` is special-cased since its
    neutral value is 1 (not 0), so "unknown" and "one node" are indistinguishable and the larger
    observation must win."""
    out = replace(base)
    for f in fields(CpuInfo):
        if f.name in ("flags", "numa_nodes"):
            continue
        if not getattr(out, f.name) and getattr(extra, f.name):
            setattr(out, f.name, getattr(extra, f.name))
    out.flags = set(base.flags) | set(extra.flags)
    out.numa_nodes = max(1, base.numa_nodes, extra.numa_nodes)
    return out


# =============================================================================================
# Memory — pure parsers
# =============================================================================================
def _parse_proc_meminfo(text: str) -> Dict[str, int]:
    """Parse ``/proc/meminfo`` into a ``{key: bytes}`` dict (values there are kB, i.e. KiB).

    The key that matters is ``MemAvailable``, not ``MemFree``. ``MemFree`` counts only untouched
    pages and reads catastrophically low on any machine that has been up for an hour, because Linux
    correctly spends idle RAM on page cache; ``MemAvailable`` is the kernel's own estimate of what a
    new allocation could actually get, reclaim included. Planning a model size against ``MemFree``
    would reject configurations that fit comfortably."""
    out: Dict[str, int] = {}
    for raw in (text or "").splitlines():
        if ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        value = value.strip()
        if not value:
            continue
        number = _to_int(value)
        multiplier = KIB if value.lower().endswith("kb") else 1
        out[key.strip()] = number * multiplier
    return out


def _parse_dmidecode_memory(text: str) -> Tuple[str, int, int, int]:
    """Parse ``dmidecode -t memory`` into ``(kind, speed_mhz, populated_modules, channels)``.

    ``dmidecode`` reads SMBIOS, which is the FIRMWARE'S CLAIM about the installed modules — a
    spec-sheet number, so it lands in ``MemoryInfo.speed_mhz``/``kind`` and never anywhere near a
    ``measured_*`` field. We prefer ``Configured Memory Speed`` (what the modules are actually
    clocked at after XMP/EXPO or, more often, after being downclocked to JEDEC) over ``Speed`` (what
    they are rated for), because the configured value is what the memory controller is doing today.

    Channel counting is the honest-uncertainty case: SMBIOS names a locator per module, and only
    some firmwares encode the channel in it. When they do (``ChannelA-DIMM0``, ``P0 CHANNEL A``) we
    count distinct channels; when they do not we return ``0`` for channels rather than passing off
    the module count as a channel count — four DIMMs on a dual-channel desktop board would otherwise
    double the apparent bandwidth."""
    kind = ""
    speed = 0
    configured = 0
    populated = 0
    locators: List[str] = []
    in_device = False
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        # dmidecode's structure: an unindented, colon-free line opens a section ("Memory Device",
        # "Physical Memory Array", "Handle 0x0043, DMI type 17, 34 bytes"); its fields follow
        # indented. Tracking that explicitly keeps "Speed:" from the Physical Memory Array section
        # (and from the tool's own preamble) out of the module figures.
        if ":" not in line and not raw[:1].isspace():
            in_device = line.lower() == "memory device"
            continue
        if not in_device or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if key == "size":
            if value and "no module" not in value.lower():
                populated += 1
        elif key == "type" and value and value.lower() not in ("unknown", "other"):
            kind = kind or value.lower()
        elif key == "speed":
            speed = max(speed, _to_int(value))
        elif key == "configured memory speed":
            configured = max(configured, _to_int(value))
        elif key in ("locator", "bank locator"):
            locators.append(value)
    return kind, (configured or speed), populated, _channels_from_locators(locators)


def _channels_from_locators(labels: Iterable[str]) -> int:
    """Count DISTINCT memory channels named by SMBIOS locator strings, or ``0`` if unnameable.

    Firmwares write locators like ``Controller0-ChannelA-DIMM0``, ``P0 CHANNEL A``, ``DIMM_A1``.
    The first two shapes name the channel explicitly; the third encodes it as the letter before the
    slot number. Anything else returns 0 = unknown, which is the answer that keeps the planner from
    multiplying a per-channel bandwidth prior by a made-up channel count."""
    channels: set[str] = set()
    saw_label = False
    for label in labels:
        text = str(label or "").strip()
        if not text:
            continue
        saw_label = True
        match = re.search(r"channel[\s_-]*([a-z0-9])", text, re.IGNORECASE)
        if match:
            channels.add(match.group(1).upper())
            continue
        match = re.search(r"dimm[\s_-]*([a-z])\d", text, re.IGNORECASE)
        if match:
            channels.add(match.group(1).upper())
    if not saw_label:
        return 0
    return len(channels)


def _parse_win32_physicalmemory_json(text: str) -> Tuple[int, str, int, int, int]:
    """Parse ``Get-CimInstance Win32_PhysicalMemory`` JSON.

    Returns ``(total_bytes, kind, speed_mhz, modules, channels)``. ``Capacity`` arrives as a STRING
    in PowerShell 5.1 (uint64 values exceed JSON's safe integer range in its serializer), which is
    why every numeric field goes through the tolerant coercers. ``ConfiguredClockSpeed`` is
    preferred over ``Speed`` for the same reason as in ``dmidecode``: it is the clock in effect
    rather than the module's rating. ``SMBIOSMemoryType`` is mapped through the SMBIOS table; the
    older ``MemoryType`` field is not consulted because Microsoft froze it at 0/24 on modern
    hardware and it would report DDR3 for a DDR5 machine.

    The summed capacity here is the physically installed total, which can exceed the OS-visible
    total (firmware reservations, an iGPU carve-out). Callers should prefer the OS figure for
    availability decisions and use this one for identifying the module configuration."""
    records = _json_records(text)
    total = 0
    speed = 0
    kind = ""
    locators: List[str] = []
    modules = 0
    for record in records:
        capacity = _to_int(_get_ci(record, "Capacity"))
        if capacity <= 0:
            continue
        modules += 1
        total += capacity
        configured = _to_int(_get_ci(record, "ConfiguredClockSpeed"))
        rated = _to_int(_get_ci(record, "Speed"))
        speed = max(speed, configured or rated)
        code = _to_int(_get_ci(record, "SMBIOSMemoryType"), -1)
        if not kind and code in _SMBIOS_MEMORY_TYPES:
            kind = _SMBIOS_MEMORY_TYPES[code]
        for name in ("DeviceLocator", "BankLabel", "Tag"):
            value = _get_ci(record, name)
            if value:
                locators.append(str(value))
    return total, kind or "unknown", speed, modules, _channels_from_locators(locators)


def _parse_vm_stat(text: str) -> Tuple[int, int]:
    """Parse macOS ``vm_stat`` into ``(page_size_bytes, available_bytes)``.

    The page size is read from the header line (``page size of 16384 bytes`` on Apple Silicon,
    4096 on Intel) rather than assumed — assuming 4096 on an M-series Mac would understate every
    figure by 4x. "Available" is computed as free + inactive + speculative + purgeable, which is
    the same set macOS itself treats as reclaimable; wired and active pages are excluded because a
    new allocation cannot have them. Returns ``(0, 0)`` when the header is missing, because without
    the page size the counters are dimensionless."""
    body = text or ""
    header = re.search(r"page size of (\d+) bytes", body)
    if not header:
        return 0, 0
    page = int(header.group(1))
    counters: Dict[str, int] = {}
    for raw in body.splitlines():
        if ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        counters[key.strip().lower()] = _to_int(value)
    available_pages = sum(counters.get(name, 0) for name in
                          ("pages free", "pages inactive", "pages speculative", "pages purgeable"))
    return page, available_pages * page


# =============================================================================================
# GPU — pure parsers
# =============================================================================================
def _parse_nvidia_smi_csv(text: str) -> List[GpuInfo]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits``.

    Expected column order, which is the one :func:`_detect_gpus_nvidia` requests::

        index, name, memory.total, memory.free, driver_version, pcie.link.gen.current,
        pcie.link.width.current

    Parsing is strict where it must be and tolerant where it can be. Strict: a row whose first
    column is not an integer is DISCARDED, which is what rejects nvidia-smi's error prose ("No
    devices were found", "Failed to initialize NVML", "Field ... is not a valid field to query")
    without needing to enumerate the wordings. Tolerant: rows may be SHORT — an older driver that
    does not know ``pcie.link.*`` yields five columns — and every individual cell may be ``[N/A]``
    or ``[Not Supported]``, both of which become the neutral default rather than a zero we would
    later mistake for a measurement.

    Memory columns are MiB (``nounits`` strips the suffix, it does not change the unit) and are
    converted to bytes here so no caller has to remember that."""
    gpus: List[GpuInfo] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 2:
            continue
        if not re.fullmatch(r"\d+", cells[0]):
            continue  # not a data row (error text, banner, header)
        gpu = GpuInfo(index=int(cells[0]), vendor="NVIDIA", backend="cuda")
        gpu.name = cells[1] if len(cells) > 1 and not _missing(cells[1]) else ""
        if len(cells) > 2:
            gpu.vram_total_bytes = _to_int(cells[2]) * MIB
        if len(cells) > 3:
            gpu.vram_available_bytes = _to_int(cells[3]) * MIB
        if len(cells) > 4 and not _missing(cells[4]):
            gpu.driver_version = cells[4]
        if len(cells) > 5:
            gpu.pcie_gen = _to_int(cells[5])
        if len(cells) > 6:
            gpu.pcie_width = _to_int(cells[6])
        gpus.append(gpu)
    return gpus


def _parse_nvidia_smi_compute_cap(text: str) -> Dict[int, str]:
    """Parse ``--query-gpu=index,compute_cap`` into ``{index: "8.9"}``.

    A separate query because ``compute_cap`` is unsupported on drivers older than 495, and asking
    for it in the main query would make nvidia-smi reject the WHOLE query and report no GPUs at
    all. Rows that are not ``int, float`` are skipped for the same reason as above."""
    caps: Dict[int, str] = {}
    for raw in (text or "").splitlines():
        cells = [c.strip() for c in raw.strip().split(",")]
        if len(cells) < 2 or not re.fullmatch(r"\d+", cells[0]):
            continue
        if _missing(cells[1]) or not re.fullmatch(r"\d+(?:\.\d+)?", cells[1]):
            continue
        caps[int(cells[0])] = cells[1]
    return caps


def _parse_rocm_smi_json(mem_text: str, name_text: str = "", driver_text: str = "") -> List[GpuInfo]:
    """Parse ``rocm-smi --showmeminfo vram --json`` (+ optional product-name / driver JSON).

    ``rocm-smi``'s JSON is a mapping keyed by ``card0``, ``card1``, ... (newer builds also add a
    ``system`` key, which is skipped) with human-readable, RELEASE-DEPENDENT field names inside
    (``"VRAM Total Memory (B)"``, ``"Card series"`` vs ``"Card Series"``, ``"Card SKU"``). Every
    lookup is therefore case-insensitive over a list of known aliases; a rename in the next ROCm
    release costs us a field, not a crash.

    VRAM figures are already in BYTES here (unlike nvidia-smi's MiB), and "available" is derived as
    total minus used, because ROCm reports used rather than free. Backend is ``rocm`` (llama.cpp's
    HIP build), which is what the launcher needs to know."""
    gpus: Dict[int, GpuInfo] = {}
    for key, record in sorted(_json_object(mem_text).items()):
        index = _card_index(key)
        if index is None or not isinstance(record, dict):
            continue
        total = _to_int(_get_ci(record, "VRAM Total Memory (B)", "VRAM Total Memory(B)",
                                "VRAM Total Memory"))
        used = _to_int(_get_ci(record, "VRAM Total Used Memory (B)", "VRAM Total Used Memory(B)",
                               "VRAM Total Used Memory"))
        gpu = GpuInfo(index=index, vendor="AMD", backend="rocm", vram_total_bytes=total,
                      vram_available_bytes=max(0, total - used))
        gpus[index] = gpu
    for key, record in _json_object(name_text).items():
        index = _card_index(key)
        if index is None or not isinstance(record, dict):
            continue
        gpu = gpus.get(index) or GpuInfo(index=index, vendor="AMD", backend="rocm")
        name = _get_ci(record, "Card series", "Card Series", "Card model", "Card Model",
                       "Device Name", "Card SKU")
        if name and not _missing(str(name)):
            gpu.name = str(name).strip()
        gpus[index] = gpu
    driver = ""
    for record in _json_object(driver_text).values():
        if isinstance(record, dict):
            value = _get_ci(record, "Driver version", "Driver Version")
            if value and not _missing(str(value)):
                driver = str(value).strip()
                break
    if driver:
        for gpu in gpus.values():
            gpu.driver_version = driver
    return [gpus[i] for i in sorted(gpus)]


def _json_object(text: str) -> Dict[str, Any]:
    """Decode text expected to be a JSON OBJECT; ``{}`` for anything else (including a bare list)."""
    body = (text or "").strip()
    if not body:
        return {}
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _card_index(key: str) -> Optional[int]:
    """``"card0"`` / ``"GPU[1]"`` / ``"card 2"`` -> the integer index; ``None`` for ``"system"``."""
    match = re.search(r"(\d+)", str(key or ""))
    if not match:
        return None
    if not re.match(r"^\s*(card|gpu)", str(key), re.IGNORECASE):
        return None
    return int(match.group(1))


def _parse_xpu_smi_json(text: str) -> List[GpuInfo]:
    """Parse ``xpu-smi discovery -j`` (Intel Data Center / Arc GPUs).

    The payload is ``{"device_list": [{"device_id": 0, "device_name": ..., "device_type": "GPU",
    "memory_physical_size_byte": ...}]}``. Some builds report the size in MiB under
    ``memory_physical_size`` instead, so both spellings are accepted with their respective units.
    Non-GPU entries (the tool can enumerate other accelerators) are skipped. Backend is ``sycl``,
    which is what llama.cpp calls its oneAPI build."""
    payload = _json_object(text)
    devices = payload.get("device_list")
    if not isinstance(devices, list):
        return []
    gpus: List[GpuInfo] = []
    for record in devices:
        if not isinstance(record, dict):
            continue
        kind = str(_get_ci(record, "device_type") or "GPU")
        if "gpu" not in kind.lower():
            continue
        total = _to_int(_get_ci(record, "memory_physical_size_byte"))
        if not total:
            total = _to_int(_get_ci(record, "memory_physical_size")) * MIB
        gpus.append(GpuInfo(
            index=_to_int(_get_ci(record, "device_id", "deviceId")),
            vendor="Intel",
            name=str(_get_ci(record, "device_name", "deviceName") or "").strip(),
            backend="sycl",
            vram_total_bytes=total,
            driver_version=str(_get_ci(record, "driver_version", "gfx_firmware_version") or "").strip(),
        ))
    return gpus


def _parse_clinfo(text: str) -> List[GpuInfo]:
    """Parse ``clinfo`` output for OpenCL GPU devices — the last-resort discovery path.

    Used only when no vendor tool is present. It is a weak source and treated as one: OpenCL
    reports ``Global memory size`` for the device, which is the addressable pool rather than the
    free pool, so ``vram_available_bytes`` is left at 0 (unknown) instead of being copied from
    total. The backend is ``opencl``/``vulkan``-class, i.e. a fallback llama.cpp build.

    The parser is a small state machine: a ``Device Name`` line opens a device, ``Device Type``
    filters to GPUs, ``Global memory size`` closes it. Devices whose type line never appears are
    kept (some drivers omit it under ``clinfo``'s short form) since discarding them would hide a
    real GPU on exactly the machines that have no better tool."""
    gpus: List[GpuInfo] = []
    current: Optional[Dict[str, str]] = None

    def flush() -> None:
        if not current:
            return
        kind = current.get("type", "gpu").lower()
        if "gpu" not in kind:
            return
        vendor = current.get("vendor", "")
        gpus.append(GpuInfo(
            index=len(gpus),
            vendor=vendor.strip(),
            name=current.get("name", "").strip(),
            backend="opencl",
            vram_total_bytes=_to_int(current.get("memory", "")),
        ))

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("device name"):
            flush()
            current = {"name": line[len("device name"):].strip()}
        elif current is not None and lowered.startswith("device type"):
            current["type"] = line[len("device type"):].strip()
        elif current is not None and lowered.startswith("device vendor"):
            current["vendor"] = line[len("device vendor"):].strip()
        elif current is not None and lowered.startswith("global memory size"):
            current["memory"] = line[len("global memory size"):].strip()
    flush()
    return gpus


def _parse_system_profiler_displays(text: str, ram_total_bytes: int = 0) -> List[GpuInfo]:
    """Parse ``system_profiler SPDisplaysDataType -json`` into Apple GPU records.

    On Apple Silicon there is no VRAM to report and the tool does not pretend otherwise, so this is
    where the module's one documented estimate lands: ``vram_total_bytes`` is set to
    ``APPLE_UNIFIED_VRAM_FRACTION`` of ``ram_total_bytes``, ``unified_memory`` is set True so no
    caller adds it to system RAM as if the two were separate pools, and ``notes`` records the
    derivation IN THE RECORD so a profile read back later still says the number was derived. With
    ``ram_total_bytes=0`` (RAM detection failed) the VRAM figure stays 0 rather than becoming a
    fraction of nothing.

    Discrete AMD GPUs in Intel Macs appear in the same payload with a real ``spdisplays_vram``
    string (``"8 GB"``); those are reported with ``unified_memory=False`` and no note, because that
    number IS a measurement of a real pool. Backend is ``metal`` either way."""
    payload = _json_object(text)
    entries = payload.get("SPDisplaysDataType")
    if not isinstance(entries, list):
        return []
    gpus: List[GpuInfo] = []
    for record in entries:
        if not isinstance(record, dict):
            continue
        name = str(_get_ci(record, "sppci_model", "_name", "spdisplays_device-id") or "").strip()
        vram_label = _get_ci(record, "spdisplays_vram", "spdisplays_vram_shared", "_spdisplays_vram")
        vendor = str(_get_ci(record, "spdisplays_vendor", "sppci_vendor") or "").strip()
        gpu = GpuInfo(index=len(gpus), name=name, backend="metal",
                      vendor="Apple" if "apple" in (vendor + name).lower() else vendor or "Apple")
        if vram_label and not _missing(str(vram_label)):
            gpu.vram_total_bytes = _parse_size_label(str(vram_label))
        if gpu.vram_total_bytes <= 0:
            gpu.unified_memory = True
            if ram_total_bytes > 0:
                gpu.vram_total_bytes = int(ram_total_bytes * APPLE_UNIFIED_VRAM_FRACTION)
                gpu.notes = (
                    f"unified memory: vram_total_bytes is an ESTIMATE = "
                    f"{APPLE_UNIFIED_VRAM_FRACTION:.2f} x system RAM (macOS reports no VRAM for "
                    f"Apple Silicon; the real ceiling is the Metal wired limit, tunable via "
                    f"iogpu.wired_limit_mb). Not measured; do not add to system RAM."
                )
            else:
                gpu.notes = ("unified memory: system RAM unknown, so no VRAM figure could be "
                             "derived. Not measured.")
        gpus.append(gpu)
    return gpus


# =============================================================================================
# Storage — pure parsers
# =============================================================================================
def _disk_kind_from_rotational(device_name: str, rotational_text: str) -> str:
    """Classify a Linux block device from its name and ``queue/rotational``.

    Name first: anything called ``nvme*`` is NVMe regardless of what ``rotational`` says, and the
    distinction matters because the EXTREME_SSD execution mode is merely slow on NVMe and hopeless
    on anything else. Then the kernel's own flag: ``0`` is non-rotational (SSD), ``1`` is a spinning
    disk. Note the flag is a property of the QUEUE, so virtual devices, some USB bridges and many
    hypervisors report ``0`` for hardware that is not solid state — hence "unknown" stays a legal
    and frequently correct answer when neither signal is present."""
    name = (device_name or "").strip().lower()
    if name.startswith("nvme"):
        return "nvme"
    flag = (rotational_text or "").strip()
    if flag == "0":
        return "ssd"
    if flag == "1":
        return "hdd"
    return "unknown"


def _parse_windows_volume_json(text: str) -> Tuple[str, str]:
    """Parse the combined ``MediaType``/``BusType``/``FileSystem`` JSON into ``(kind, filesystem)``.

    Windows exposes the media class through the Storage module (``Get-PhysicalDisk``), whose
    ``MediaType`` and ``BusType`` come back either as friendly strings ("SSD", "NVMe") or as the raw
    enum ordinals depending on the PowerShell version doing the serializing, so both are accepted.
    ``BusType = NVMe`` outranks ``MediaType = SSD``, because every NVMe device is an SSD but the
    reverse is not true and the NVMe distinction is the one the planner acts on. An "Unspecified"
    media type on an unrecognized bus yields ``"unknown"``, which is common on RAID and virtual
    disks and must not be guessed at."""
    records = _json_records(text)
    if not records:
        return "unknown", ""
    record = records[0]
    media = str(_get_ci(record, "MediaType") or "").strip().lower()
    bus = str(_get_ci(record, "BusType") or "").strip().lower()
    filesystem = str(_get_ci(record, "FileSystem", "FileSystemType") or "").strip()
    media_by_ordinal = {"0": "", "3": "hdd", "4": "ssd", "5": "scm"}
    bus_by_ordinal = {"17": "nvme", "11": "sata", "7": "usb", "8": "raid", "10": "sas"}
    if media.isdigit():
        media = media_by_ordinal.get(media, "")
    if bus.isdigit():
        bus = bus_by_ordinal.get(bus, "")
    if "nvme" in bus:
        return "nvme", filesystem
    if "ssd" in media:
        return "ssd", filesystem
    if "hdd" in media:
        return "hdd", filesystem
    if "scm" in media:
        return "ssd", filesystem
    return "unknown", filesystem


def _parse_diskutil_plist(text: str) -> Tuple[str, str]:
    """Parse ``diskutil info -plist <path>`` into ``(kind, filesystem)``.

    Apple ships the answer as a property list, so we use stdlib ``plistlib`` rather than regexing
    XML. ``SolidState`` is the authoritative boolean; when it is true we additionally check the
    protocol/media name for "NVMe"/"Apple Fabric" to distinguish an internal NVMe from a SATA SSD.
    A missing ``SolidState`` key (network volumes, disk images) gives ``"unknown"``, and the
    filesystem comes from ``FilesystemType`` (``apfs``, ``hfs``) when present."""
    body = (text or "").strip()
    if not body:
        return "unknown", ""
    try:
        data = plistlib.loads(body.encode("utf-8"))
    except Exception:
        return "unknown", ""
    if not isinstance(data, dict):
        return "unknown", ""
    filesystem = str(data.get("FilesystemType") or data.get("FilesystemName") or "").strip()
    solid = data.get("SolidState")
    protocol = " ".join(str(data.get(k) or "") for k in
                        ("BusProtocol", "MediaName", "DeviceNode", "IORegistryEntryName")).lower()
    if solid is True:
        if "nvme" in protocol or "apple fabric" in protocol or "pci-express" in protocol:
            return "nvme", filesystem
        return "ssd", filesystem
    if solid is False:
        return "hdd", filesystem
    return "unknown", filesystem


def _parse_proc_mounts(text: str) -> List[Tuple[str, str, str]]:
    """Parse ``/proc/mounts`` into ``[(mountpoint, fstype, device)]``.

    Octal escapes (``\\040`` for a space) are decoded, because a model directory on a volume with a
    space in its name is not exotic on a desktop Linux box."""
    out: List[Tuple[str, str, str]] = []
    for raw in (text or "").splitlines():
        parts = raw.split()
        if len(parts) < 3:
            continue
        device, mountpoint, fstype = parts[0], parts[1], parts[2]
        mountpoint = re.sub(r"\\(\d{3})", lambda m: chr(int(m.group(1), 8)), mountpoint)
        out.append((mountpoint, fstype, device))
    return out


def _filesystem_for_path(mounts: Sequence[Tuple[str, str, str]], path: str) -> str:
    """The fstype of the LONGEST mountpoint that is a prefix of ``path`` (``""`` if none).

    Longest-prefix because mounts nest: ``/`` and ``/home`` and ``/home/user/models`` can all be
    prefixes of the same path, and only the deepest one describes the filesystem the bytes are on."""
    target = str(path or "")
    best = ""
    best_len = -1
    for mountpoint, fstype, _device in mounts:
        if (target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/")
                or mountpoint == "/") and len(mountpoint) > best_len:
            best_len = len(mountpoint)
            best = fstype
    return best


# =============================================================================================
# Collectors — the thin layer that actually talks to the machine
# =============================================================================================
def _detect_cpu(runner: Runner, system: str, bundle: Optional[Dict[str, str]] = None) -> CpuInfo:
    """Assemble a :class:`CpuInfo` for this platform, filling gaps in order of trustworthiness.

    ``bundle`` is the pre-fetched Windows CIM payload (see :func:`_windows_cim_script`); when it is
    absent the Windows collector runs its own query, so every collector stays usable on its own."""
    if system == "Linux":
        return _detect_cpu_linux(runner)
    if system == "Windows":
        return _detect_cpu_windows(runner, bundle)
    if system == "Darwin":
        return _detect_cpu_macos(runner)
    return _detect_cpu_generic()


def _detect_cpu_generic() -> CpuInfo:
    """The floor every platform gets: ``platform`` + ``os.cpu_count``, nothing invented.

    ``os.cpu_count()`` counts LOGICAL processors, so it lands in ``logical_cores`` and
    ``physical_cores`` stays 0 (unknown) rather than being set to the same number — a plan that
    assumed 32 physical cores on a 16-core/32-thread machine would oversubscribe every thread pool
    it configures."""
    return CpuInfo(
        model=platform.processor() or "",
        arch=platform.machine() or "",
        logical_cores=os.cpu_count() or 0,
    )


def _detect_cpu_linux(runner: Runner) -> CpuInfo:
    """``/proc/cpuinfo`` (authoritative), then ``lscpu`` for caches/clocks, then ``/sys`` for NUMA."""
    cpu = _parse_proc_cpuinfo(_read_text("/proc/cpuinfo"))
    cpu = _merge_cpu(cpu, _parse_lscpu(runner(["lscpu"], DEFAULT_TIMEOUT_S)))
    if not cpu.logical_cores:
        cpu.logical_cores = os.cpu_count() or 0
    nodes = 0
    node_root = Path("/sys/devices/system/node")
    try:
        nodes = sum(1 for entry in node_root.iterdir()
                    if entry.is_dir() and re.fullmatch(r"node\d+", entry.name))
    except OSError:
        nodes = 0
    if nodes:
        cpu.numa_nodes = max(1, nodes)
    return cpu


def _detect_cpu_windows(runner: Runner, bundle: Optional[Dict[str, str]] = None) -> CpuInfo:
    """PowerShell CIM for the model/cores/clock/cache, ctypes for the only observable ISA flags.

    The flag path is two-tier and the tiers are not equivalent:
    :func:`_windows_isa_flags` OBSERVES via the kernel, and only if that returns nothing at all do
    we fall back to :func:`_infer_x86_flags_from_model`, which INFERS. The distinction is preserved
    by never merging the two — an inference is used only in the total absence of observation."""
    if bundle is not None:
        text = bundle.get("processor", "")
    else:
        text = _powershell(runner, _windows_cim_script(""))
        text = _split_windows_bundle(text).get("processor", "")
    cpu = _parse_win32_processor_json(text)
    cpu = _merge_cpu(cpu, _detect_cpu_generic())
    observed = _safe(lambda: _windows_isa_flags(), set())
    if observed:
        cpu.flags |= observed
    else:
        cpu.flags |= _infer_x86_flags_from_model(cpu.model)
    return cpu


def _detect_cpu_macos(runner: Runner) -> CpuInfo:
    """``sysctl`` for identity/cores/clocks, ``hw.optional.*`` for the ISA flags.

    Two sysctl calls rather than one ``sysctl -a``: the full dump is thousands of lines and includes
    kernel state we have no business reading. On Apple Silicon ``hw.cpufrequency`` is absent (the
    SoC does not publish a fixed clock), so clock fields stay 0 = unknown, which is correct — there
    is no single frequency to report on a P/E-core design."""
    keys = ["machdep.cpu.brand_string", "machdep.cpu.vendor", "hw.physicalcpu", "hw.logicalcpu",
            "hw.ncpu", "hw.cpufrequency", "hw.cpufrequency_max", "hw.l2cachesize",
            "hw.l3cachesize", "hw.packages"]
    kv = _parse_sysctl_kv(runner(["sysctl"] + keys, DEFAULT_TIMEOUT_S))
    cpu = CpuInfo(
        model=kv.get("machdep.cpu.brand_string", ""),
        vendor=kv.get("machdep.cpu.vendor", "Apple" if platform.machine() == "arm64" else ""),
        arch=platform.machine(),
        physical_cores=_to_int(kv.get("hw.physicalcpu", "")),
        logical_cores=_to_int(kv.get("hw.logicalcpu", "")) or _to_int(kv.get("hw.ncpu", "")),
        base_mhz=_to_float(kv.get("hw.cpufrequency", "")) / 1e6,
        max_mhz=_to_float(kv.get("hw.cpufrequency_max", "")) / 1e6,
        l2_bytes=_to_int(kv.get("hw.l2cachesize", "")),
        l3_bytes=_to_int(kv.get("hw.l3cachesize", "")),
    )
    cpu.flags |= _parse_sysctl_cpu_flags(runner(["sysctl", "hw.optional"], DEFAULT_TIMEOUT_S))
    if not cpu.logical_cores:
        cpu.logical_cores = os.cpu_count() or 0
    return cpu


def _detect_memory(runner: Runner, system: str, bundle: Optional[Dict[str, str]] = None) -> MemoryInfo:
    """Assemble a :class:`MemoryInfo`: OS totals first, firmware's module claims second."""
    if system == "Linux":
        return _detect_memory_linux(runner)
    if system == "Windows":
        return _detect_memory_windows(runner, bundle)
    if system == "Darwin":
        return _detect_memory_macos(runner)
    return MemoryInfo()


def _detect_memory_linux(runner: Runner) -> MemoryInfo:
    """``/proc/meminfo`` for the real numbers; ``dmidecode`` for speed/kind IF it happens to work.

    ``dmidecode`` is invoked plainly — never through ``sudo``, never with a prompt. Unprivileged, it
    fails with a permission message on stderr and prints nothing usable, which our runner turns into
    ``""`` and the parser turns into "unknown". That is the intended common case: the fleet does not
    escalate privilege to learn a decorative field."""
    meminfo = _parse_proc_meminfo(_read_text("/proc/meminfo"))
    memory = MemoryInfo(
        total_bytes=meminfo.get("MemTotal", 0),
        available_bytes=meminfo.get("MemAvailable", meminfo.get("MemFree", 0)),
    )
    kind, speed, _modules, channels = _parse_dmidecode_memory(
        runner(["dmidecode", "-t", "memory"], DEFAULT_TIMEOUT_S))
    memory.kind = kind or "unknown"
    memory.speed_mhz = speed
    memory.channels = channels
    return memory


def _detect_memory_windows(runner: Runner, bundle: Optional[Dict[str, str]] = None) -> MemoryInfo:
    """``GlobalMemoryStatusEx`` via ctypes for total/available; CIM for the module configuration.

    The ctypes call is used for the totals rather than CIM because it is instantaneous, cannot fail
    on a machine where the WMI service is unhealthy, and reports the OS's view (what a process can
    actually get) instead of the firmware's installed total. The CIM query is still made for
    ``kind``/``speed_mhz``/``channels``, which the API does not expose."""
    memory = MemoryInfo()
    status = _safe(_global_memory_status, None)
    if status:
        memory.total_bytes, memory.available_bytes = status
    if bundle is not None:
        text = bundle.get("memory", "")
    else:
        text = _split_windows_bundle(_powershell(runner, _windows_cim_script(""))).get("memory", "")
    total, kind, speed, _modules, channels = _parse_win32_physicalmemory_json(text)
    memory.kind = kind
    memory.speed_mhz = speed
    memory.channels = channels
    if not memory.total_bytes:
        memory.total_bytes = total
    return memory


def _global_memory_status() -> Optional[Tuple[int, int]]:
    """``(total_bytes, available_bytes)`` from Win32 ``GlobalMemoryStatusEx``, or ``None``."""
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _detect_memory_macos(runner: Runner) -> MemoryInfo:
    """``sysctl hw.memsize`` for total, ``vm_stat`` for available, and the kind we can be sure of.

    ``kind`` is set to ``"unified"`` on Apple Silicon because that is a structural fact about the
    SoC, not a guess: the CPU and GPU address the same LPDDR. Speed and channel count are left at 0
    — Apple publishes neither through any unprivileged interface, and the memory bandwidth that
    matters on these machines (200-800 GB/s depending on the die) is not derivable from a channel
    count anyway. If the caller wants a bandwidth figure here, it has to be measured."""
    kv = _parse_sysctl_kv(runner(["sysctl", "hw.memsize"], DEFAULT_TIMEOUT_S))
    total = _to_int(kv.get("hw.memsize", ""))
    _page, available = _parse_vm_stat(runner(["vm_stat"], DEFAULT_TIMEOUT_S))
    kind = "unified" if platform.machine() == "arm64" else "unknown"
    return MemoryInfo(total_bytes=total, available_bytes=available, kind=kind)


def _detect_gpus(runner: Runner, system: str, ram_total_bytes: int = 0,
                 use_nvml: bool = True) -> List[GpuInfo]:
    """Enumerate accelerators from every vendor tool present, in order of authority.

    NVIDIA first via NVML (in-process, the same library ``nvidia-smi`` wraps) and then via
    ``nvidia-smi`` itself; AMD via ``rocm-smi``; Intel via ``xpu-smi``; Apple via
    ``system_profiler``. ``clinfo`` is consulted ONLY when nothing else found anything, since it
    would otherwise re-report the same devices under weaker information.

    A missing tool contributes zero devices. A machine with no accelerators therefore returns ``[]``
    and that is a complete, valid answer — CPU_RAM is a supported execution mode, not a failure.

    ``GpuInfo.index`` is deliberately left as the VENDOR's index, not renumbered globally, because
    it is what ``CUDA_VISIBLE_DEVICES`` / ``HIP_VISIBLE_DEVICES`` and llama.cpp's ``--main-gpu``
    mean by that number. The consequence, stated so nobody debugs it twice: on a mixed-vendor
    machine (an NVIDIA card plus an Intel iGPU, say) two entries can legitimately share
    ``index=0``. Callers must therefore select devices by ``(backend, index)``, never by index
    alone."""
    gpus: List[GpuInfo] = []
    if use_nvml:
        gpus.extend(_safe(_gpus_from_pynvml, []))
    if not gpus:
        gpus.extend(_safe(lambda: _detect_gpus_nvidia(runner), []))
    gpus.extend(_safe(lambda: _detect_gpus_amd(runner), []))
    gpus.extend(_safe(lambda: _detect_gpus_intel(runner), []))
    if system == "Darwin":
        gpus.extend(_safe(lambda: _detect_gpus_apple(runner, ram_total_bytes), []))
    if not gpus:
        gpus.extend(_safe(lambda: _parse_clinfo(runner(["clinfo"], DEFAULT_TIMEOUT_S)), []))
    return gpus


def _gpus_from_pynvml() -> List[GpuInfo]:
    """NVIDIA GPUs via the optional ``pynvml`` binding, or ``[]`` if it is not importable.

    Preferred over shelling out when available: it is an order of magnitude faster (no process
    spawn), it reports memory in bytes with no unit conversion, and it exposes compute capability
    and PCIe link state uniformly across driver versions instead of depending on which ``--query-gpu``
    fields that driver happens to implement. Everything is wrapped: a broken binding, a driver/
    library version mismatch, or a container without ``/dev/nvidiactl`` all yield ``[]`` and the
    ``nvidia-smi`` path is tried instead."""
    try:
        import pynvml  # type: ignore
    except Exception:
        return []
    gpus: List[GpuInfo] = []
    try:
        pynvml.nvmlInit()
    except Exception:
        return []
    try:
        driver = ""
        try:
            raw = pynvml.nvmlSystemGetDriverVersion()
            driver = raw.decode() if isinstance(raw, bytes) else str(raw)
        except Exception:
            driver = ""
        for index in range(int(pynvml.nvmlDeviceGetCount())):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            gpu = GpuInfo(index=index, vendor="NVIDIA", backend="cuda", driver_version=driver)
            try:
                name = pynvml.nvmlDeviceGetName(handle)
                gpu.name = name.decode() if isinstance(name, bytes) else str(name)
            except Exception:
                pass
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu.vram_total_bytes = int(info.total)
                gpu.vram_available_bytes = int(info.free)
            except Exception:
                pass
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                gpu.compute_capability = f"{int(major)}.{int(minor)}"
            except Exception:
                pass
            try:
                gpu.pcie_gen = int(pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle))
                gpu.pcie_width = int(pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle))
            except Exception:
                pass
            gpus.append(gpu)
    except Exception:
        return gpus
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return gpus


def _detect_gpus_nvidia(runner: Runner) -> List[GpuInfo]:
    """``nvidia-smi`` CSV query, plus a second query for compute capability.

    The compute-capability query is separate on purpose: ``compute_cap`` did not exist before driver
    495, and nvidia-smi rejects an entire query containing one unknown field. Folding it into the
    main query would turn "old driver" into "no GPUs detected"."""
    text = runner([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version,"
        "pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ], DEFAULT_TIMEOUT_S)
    gpus = _parse_nvidia_smi_csv(text)
    if not gpus:
        return []
    caps = _parse_nvidia_smi_compute_cap(
        runner(["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader,nounits"],
               DEFAULT_TIMEOUT_S))
    for gpu in gpus:
        gpu.compute_capability = caps.get(gpu.index, "")
    return gpus


def _detect_gpus_amd(runner: Runner) -> List[GpuInfo]:
    """``rocm-smi`` VRAM + product name + driver version, all in JSON mode."""
    mem = runner(["rocm-smi", "--showmeminfo", "vram", "--json"], DEFAULT_TIMEOUT_S)
    if not mem.strip():
        return []
    names = runner(["rocm-smi", "--showproductname", "--json"], DEFAULT_TIMEOUT_S)
    driver = runner(["rocm-smi", "--showdriverversion", "--json"], DEFAULT_TIMEOUT_S)
    return _parse_rocm_smi_json(mem, names, driver)


def _detect_gpus_intel(runner: Runner) -> List[GpuInfo]:
    """``xpu-smi discovery -j`` for Intel Data Center / Arc parts."""
    text = runner(["xpu-smi", "discovery", "-j"], DEFAULT_TIMEOUT_S)
    return _parse_xpu_smi_json(text)


def _detect_gpus_apple(runner: Runner, ram_total_bytes: int) -> List[GpuInfo]:
    """``system_profiler SPDisplaysDataType -json``; unified VRAM derived from system RAM.

    ``system_profiler`` is slow (it can take a second), which is acceptable because it runs once per
    detection and only on macOS. See :func:`_parse_system_profiler_displays` for the estimate this
    path introduces and how it is labelled."""
    text = runner(["system_profiler", "SPDisplaysDataType", "-json"], POWERSHELL_TIMEOUT_S)
    return _parse_system_profiler_displays(text, ram_total_bytes)


def fleet_cache_dir() -> Path:
    """The fleet's cache root, as owned by :func:`forgeloop.fleet.cache.cache_root`.

    Delegates rather than re-deriving. This is the directory whose FREE SPACE the storage collector
    reports, and that number is what the planner uses to answer "does this download fit". A local
    copy of the rule that disagreed with :mod:`forgeloop.fleet.cache` by one platform branch would
    report the free space of the wrong volume — on Windows, ``~`` and ``%LOCALAPPDATA%`` are
    routinely on different drives — and the planner would greenlight a download onto a full disk.

    Imported at call time (``cache`` imports only ``types`` and ``util``, so it cannot fail) and the
    environment is read at call time, so a test can relocate the whole fleet with ``FORGELOOP_HOME``.
    Resolved but NOT created — detection reads the world, it does not lay claim to parts of it. The
    storage collector walks up to the nearest existing ancestor for its free-space figures, which is
    on the same volume and therefore gives the same answer."""
    from forgeloop.fleet.cache import cache_root

    return cache_root()


def _detect_storage(runner: Runner, system: str, cache_dir: Optional[PathLike] = None,
                    bundle: Optional[Dict[str, str]] = None) -> List[StorageInfo]:
    """Profile the volume that would hold the weights: free/total space plus device class.

    Exactly one entry is returned — the model cache's volume — because that is the only storage the
    planner has a decision to make about (does a download fit, and is streaming from it viable).
    ``shutil.disk_usage`` is the portable source for the space figures; the device class comes from
    the per-OS probe, and ``"unknown"`` is a legal, common answer (RAID sets, network volumes,
    virtual disks) that the EXTREME_SSD gate is required to treat as "not viable" rather than
    optimistically assume."""
    target = Path(cache_dir) if cache_dir else fleet_cache_dir()
    probe = bandwidth.existing_dir(target)
    if probe is None:
        return []
    info = StorageInfo(path=str(target))
    try:
        usage = shutil.disk_usage(str(probe))
        info.free_bytes = int(usage.free)
        info.total_bytes = int(usage.total)
    except OSError:
        return [info]
    if system == "Linux":
        # Individually wrapped, not just wrapped once at the top: the device class is the least
        # important field here and the most exotic to obtain (os.major/os.minor do not even exist
        # on every platform this code can be asked to simulate). Losing it must not cost the free
        # and total space figures, which are the ones a download decision actually needs.
        info.kind = _safe(lambda: _detect_storage_kind_linux(probe), "unknown")
        info.filesystem = _safe(
            lambda: _filesystem_for_path(_parse_proc_mounts(_read_text("/proc/mounts")), str(probe)),
            "")
    elif system == "Windows":
        if bundle is not None:
            text = bundle.get("volume", "")
        else:
            drive = _windows_drive_letter(probe)
            text = _split_windows_bundle(
                _powershell(runner, _windows_cim_script(drive))).get("volume", "")
        info.kind, info.filesystem = _parse_windows_volume_json(text)
    elif system == "Darwin":
        info.kind, info.filesystem = _parse_diskutil_plist(
            runner(["diskutil", "info", "-plist", str(probe)], DEFAULT_TIMEOUT_S))
    return [info]


def _detect_storage_kind_linux(path: Path) -> str:
    """Walk ``/sys`` from the path's device number to the block device that owns ``queue/rotational``.

    ``os.stat().st_dev`` gives the device number of the filesystem; ``/sys/dev/block/<maj>:<min>``
    resolves it to the sysfs node, which for a partition (``nvme0n1p2``) has no ``queue`` directory
    — that belongs to the parent whole-disk node. So we climb until we find one, at most a few
    levels. Device-mapper, LVM, btrfs multi-device and network filesystems legitimately end this
    walk with nothing, and get ``"unknown"``."""
    if not hasattr(os, "major"):
        return "unknown"        # os.major/os.minor are Unix-only; nothing to decode a st_dev with
    try:
        stat = os.stat(str(path))
    except OSError:
        return "unknown"
    major, minor = os.major(stat.st_dev), os.minor(stat.st_dev)
    node = Path(f"/sys/dev/block/{major}:{minor}")
    try:
        node = node.resolve(strict=True)
    except OSError:
        return "unknown"
    for _ in range(4):
        rotational = node / "queue" / "rotational"
        if rotational.exists():
            return _disk_kind_from_rotational(node.name, _read_text(rotational))
        if node.parent == node or node.name in ("block", "/"):
            break
        node = node.parent
    return "unknown"


# =============================================================================================
# The entry point
# =============================================================================================
def detect(
    quick: bool = True,
    runner: Optional[Runner] = None,
    *,
    cache_dir: Optional[PathLike] = None,
    use_nvml: Optional[bool] = None,
    now: Optional[str] = None,
) -> HardwareProfile:
    """Profile this machine and return a :class:`HardwareProfile`. Never raises for hardware reasons.

    ``quick=True`` (the default) runs detection only: a handful of short-lived tool invocations and
    some file reads, no benchmarks, and no writes anywhere. ``quick=False`` additionally spends
    about a second on :mod:`forgeloop.fleet.bandwidth` to fill ``memory.measured_*``,
    ``storage[*].measured_*`` and ``interconnect`` — and copies the benchmark's own honesty caveat
    into ``memory.notes``, because a measured-looking number without its provenance is worse than
    no number. Note that ``quick=False`` DOES write: the disk probe creates a temp file (removed in
    a ``finally``) on the cache volume, or in the nearest existing ancestor directory when the
    cache directory has not been created yet.

    ``runner`` replaces the subprocess layer wholesale and is how the test suite simulates other
    machines. **When a custom runner is supplied, the in-process NVML path is disabled by default**
    (override with ``use_nvml=True``): an injected runner is the hermeticity boundary, and a fake
    that returns ``""`` for everything must reliably yield zero GPUs no matter what card happens to
    be in the developer's machine. Reads of ``/proc``, ``/sys`` and the OS's own memory/disk status
    calls are not gated, since they report only this host's own capacity.

    ``cache_dir`` overrides which volume the storage entry describes (default:
    :func:`fleet_cache_dir`, honoring ``FORGELOOP_HOME``). ``now`` overrides the ``detected_at``
    stamp, which exists so tests can assert byte-identical output.

    Every collector is individually wrapped: a vendor tool that segfaults, a CIM payload that is not
    JSON, or a ``/sys`` tree with an unexpected shape costs the fields that collector would have
    filled, not the profile. The result on a fully uncooperative machine is a profile of zeros and
    ``"unknown"``s, which is a legitimate answer the planner knows how to use."""
    run: Runner = runner if runner is not None else default_runner
    use_nvml_effective = (runner is None) if use_nvml is None else bool(use_nvml)
    system = platform.system()

    # Windows: one PowerShell process for CPU + memory modules + volume. Three separate queries
    # would cost three interpreter startups (~2 s each on the development machine) for ~1.5 s of
    # actual work. Everywhere else the probes are individually cheap and stay separate.
    bundle: Optional[Dict[str, str]] = None
    if system == "Windows":
        drive = _windows_drive_letter(
            bandwidth.existing_dir(Path(cache_dir) if cache_dir else fleet_cache_dir()))
        bundle = _safe(lambda: _windows_bundle(run, drive), None)

    cpu: CpuInfo = _safe(lambda: _detect_cpu(run, system, bundle), CpuInfo())
    memory: MemoryInfo = _safe(lambda: _detect_memory(run, system, bundle), MemoryInfo())
    gpus: List[GpuInfo] = _safe(
        lambda: _detect_gpus(run, system, memory.total_bytes, use_nvml_effective), [])
    storage: List[StorageInfo] = _safe(lambda: _detect_storage(run, system, cache_dir, bundle), [])
    interconnect = InterconnectInfo()

    if not quick:
        read_gbps, copy_gbps = _safe(lambda: bandwidth.measure_ram_bandwidth(), (None, None))
        memory.measured_read_gbps = read_gbps
        memory.measured_copy_gbps = copy_gbps
        if read_gbps is not None or copy_gbps is not None:
            memory.notes = bandwidth.ram_bandwidth_note()
        for entry in storage:
            seq, rand = _safe(lambda: bandwidth.measure_disk_read(entry.path), (None, None))
            entry.measured_seq_read_gbps = seq
            entry.measured_rand_read_gbps = rand
        interconnect = _safe(lambda: bandwidth.measure_pcie(run), InterconnectInfo())

    stamp = now if now is not None else (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"))
    return HardwareProfile(
        cpu=cpu,
        memory=memory,
        gpus=gpus,
        storage=storage,
        interconnect=interconnect,
        os_name=system,
        os_version=platform.release(),
        detected_at=stamp,
    )


__all__ = [
    "APPLE_UNIFIED_VRAM_FRACTION",
    "DEFAULT_TIMEOUT_S",
    "POWERSHELL_TIMEOUT_S",
    "Runner",
    "default_runner",
    "detect",
    "fleet_cache_dir",
]
