"""Fleet types — THE CONTRACT every other fleet module codes against.

``forgeloop/fleet`` turns "I have a GPU" into "there is an optimally-configured local model serving
my agents". That pipeline is a chain of stages — detect the machine, resolve a model reference to
concrete files, estimate what fits, enumerate and rank candidate configurations, benchmark the
survivors, autotune the winner, launch it — and each stage is a separate module that must be
independently testable. This file is the only thing they share: a set of stdlib dataclasses that
name every value that crosses a stage boundary. Nothing here does I/O, spawns a process, touches a
GPU, or imports anything outside the standard library, so importing it can never fail on a machine
with no drivers, no CUDA and no network.

**The central discipline: estimated is not measured.** The whole ForgeLoop thesis is that the judge
is reality; a number that did not come from reality must say so, in the data model and not merely in
a comment. So the record types here carry provenance as a first-class field, not as folklore:

  * :class:`QuantProfile` has ``measured: bool`` — is this quantization's quality number a
    published/observed evaluation, or our prior?
  * :class:`PerfPrediction` has ``basis`` in ``{"analytic", "measured", "learned"}`` — did this
    tok/s come from an arithmetic model, from actually running the thing, or from a fit over
    previous runs on this machine?
  * :class:`MemoryInfo` / :class:`StorageInfo` separate ``speed_mhz`` (a spec-sheet number the OS
    reported) from ``measured_*_gbps`` (a number we obtained by moving bytes), and
    ``effective_bandwidth_gbps`` returns ``None`` rather than falling back to a theoretical figure.
    A ``None`` propagates into the planner as "unknown" and forces a conservative branch; a
    plausible-looking guess would propagate as fact.
  * Every optional hardware field defaults to a neutral value, so *partial* detection is a normal,
    non-crashing state. On a locked-down box we may learn nothing but core count and total RAM, and
    the planner must still produce a (cautious) answer rather than an exception.

**Fingerprinting, and why it excludes what it excludes.**
:meth:`HardwareProfile.fingerprint` is the cache key for everything expensive: benchmark results,
autotuned configs, learned performance fits. It hashes only the parts of the machine that do not
move between runs — CPU model and core counts, ISA tier, total RAM, the multiset of (GPU name, VRAM
total), and the OS name. It deliberately does NOT hash ``available_bytes``, ``vram_available_bytes``,
free disk, measured bandwidths, or the OS version: those change every time another process starts,
and a fingerprint that changes when a browser opens would make the cache useless (every run a cold
run). Storage is excluded entirely for the same reason — but note that load-time measurements DO
depend on which drive a model sits on, which is why the benchmark cache keys on the fingerprint AND
:meth:`InferenceConfig.key`, and the config key includes ``model_path`` (which encodes the drive).
Honest limitation: the fingerprint cannot see a BIOS change, a RAM speed change at the same
capacity, a driver upgrade, or a thermal-limit change. Those alter real performance while leaving
the fingerprint identical, so cached benchmark numbers are a *prior*, not a guarantee, and the
benchmark stage is expected to re-validate rather than blindly trust a hit.

**Serialization.** ``to_dict``/``from_dict`` (and the JSON wrappers) use one generic encoder pair
that walks dataclass fields via ``typing.get_type_hints``: sets serialize as SORTED lists (so a
profile written twice on the same machine is byte-identical — set iteration order is not stable
across processes), enums as their ``.value``, nested dataclasses recursively. Decoding is strict
about unknown keys (a typo or a renamed field raises :class:`FleetError` instead of being silently
dropped) and lenient about missing ones (they fall back to the dataclass default, so a cache written
by an older ForgeLoop still loads). That asymmetry is the one deliberate looseness here and it is
chosen so an upgrade never bricks a user's cache.

Every exception raised anywhere in ``forgeloop/fleet`` derives from :class:`FleetError`, so a caller
that just wants "the fleet could not do it" can catch exactly one thing.
"""
from __future__ import annotations

import json
import types as _stdlib_types
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from functools import lru_cache
from typing import Any, Dict, List, Optional, Type, TypeVar, Union, get_args, get_origin, get_type_hints

from forgeloop.fleet.util import short_hash

T = TypeVar("T")


# =============================================================================================
# Errors
# =============================================================================================
class FleetError(Exception):
    """Base for every error raised by ``forgeloop/fleet``.

    ``HubError`` (model resolution / download), ``GGUFError`` (metadata parsing), ``LaunchError``
    (server startup) and ``CatalogError`` (catalog load/validation) all subclass this, so a caller
    can wrap the whole provisioning path in one ``except FleetError`` and still surface the specific
    message. Raised directly by the strict decoders in this module."""


# =============================================================================================
# Enumerations
# =============================================================================================
class ExecutionMode(str, Enum):
    """Where the weights physically live while tokens are generated.

    The mode is the single biggest determinant of speed, because it decides which memory bus every
    token's worth of weights has to cross:

    * ``FULL_GPU``    — all layers resident in VRAM. Bound by VRAM bandwidth (hundreds of GB/s).
    * ``HYBRID``      — some layers on the GPU, the rest on the CPU. Bound by whichever side holds
                        the most bytes, plus a per-token PCIe hop for the activations.
    * ``CPU_RAM``     — everything in system RAM. Bound by DRAM bandwidth (tens of GB/s), which is
                        why a model that "fits" in RAM can still be an order of magnitude slower.
    * ``EXTREME_SSD`` — weights streamed from disk via mmap, relying on the page cache. Viable only
                        because the OS keeps the hot pages; honest expectation is single-digit or
                        sub-1 tok/s. Gated behind ``UserPreference.allow_extreme``.
    * ``MOE_STREAM``  — mixture-of-experts with only the active experts resident and the rest
                        streamed/paged. Exploits the fact that a MoE touches ``params_active``, not
                        ``params_total``, per token.

    A ``str`` enum so it serializes as its value and compares equal to a plain string in configs."""

    FULL_GPU = "full_gpu"
    HYBRID = "hybrid"
    CPU_RAM = "cpu_ram"
    EXTREME_SSD = "extreme_ssd"
    MOE_STREAM = "moe_stream"


class Profile(str, Enum):
    """What the user is optimizing for — the objective the candidate ranker maximizes.

    * ``BALANCED``    — the default trade-off between answer quality and tokens/second.
    * ``QUALITY``     — prefer the largest/least-quantized model that still runs at a usable rate.
    * ``SPEED``       — prefer throughput; accept a smaller model or a harsher quant.
    * ``EFFICIENT``   — prefer small resident footprint (leave room for the rest of the machine).
    * ``MAKE_IT_RUN`` — feasibility over everything: pick whatever will actually start, including
                        the extreme modes. The escape hatch for underpowered hardware."""

    BALANCED = "balanced"
    QUALITY = "quality"
    SPEED = "speed"
    EFFICIENT = "efficient"
    MAKE_IT_RUN = "make_it_run"


# =============================================================================================
# Generic dataclass <-> plain-data serialization
#
# One encoder pair for the whole package. Deterministic (sets sort), strict on unknown keys,
# tolerant of missing ones. Used by HardwareProfile / ModelProfile / InferenceConfig and available
# to later stages for cache records.
# =============================================================================================
_UNION_ORIGINS = {Union, getattr(_stdlib_types, "UnionType", Union)}


def _encode(value: Any) -> Any:
    """Recursively convert dataclasses/enums/sets into JSON-safe plain data.

    Sets become SORTED lists — set iteration order varies between processes (string hashing is
    randomized), and a hardware profile that serializes differently on each run would defeat both
    diffing and content-addressed caching."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (set, frozenset)):
        return sorted(_encode(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


@lru_cache(maxsize=None)
def _field_hints(cls: type) -> Dict[str, Any]:
    """Resolved type hints for a dataclass, cached.

    ``from __future__ import annotations`` makes every annotation a string, so decoding needs
    ``get_type_hints`` to turn ``"list[GpuInfo]"`` back into a real type. Resolution happens against
    this module's globals, which is why every type referenced by a fleet dataclass field must be
    defined (or imported) here."""
    return get_type_hints(cls)


def _decode(tp: Any, value: Any, where: str) -> Any:
    """Decode ``value`` into the type ``tp``. Raises :class:`FleetError` with a path on mismatch."""
    if tp is Any:
        return value
    origin = get_origin(tp)
    if origin in _UNION_ORIGINS:
        args = [a for a in get_args(tp) if a is not type(None)]
        if value is None:
            return None
        if not args:
            return value
        return _decode(args[0], value, where)
    if origin in (list, List):
        (arg,) = get_args(tp) or (Any,)
        if not isinstance(value, list):
            raise FleetError(f"{where}: expected a list, got {type(value).__name__}")
        return [_decode(arg, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin in (set, frozenset):
        (arg,) = get_args(tp) or (Any,)
        if not isinstance(value, (list, set, tuple)):
            raise FleetError(f"{where}: expected a list for a set field, got {type(value).__name__}")
        return {_decode(arg, v, where) for v in value}
    if origin in (dict, Dict):
        args = get_args(tp) or (Any, Any)
        kt, vt = args[0], args[1]
        if not isinstance(value, dict):
            raise FleetError(f"{where}: expected an object, got {type(value).__name__}")
        return {_decode(kt, k, where): _decode(vt, v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(value)
        except ValueError as exc:
            raise FleetError(f"{where}: {value!r} is not a valid {tp.__name__}") from exc
    if is_dataclass(tp) and isinstance(tp, type):
        return dc_from_dict(tp, value, where=where)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)  # JSON has one number type; 0 must decode into a float field as 0.0
    return value


def dc_to_dict(obj: Any) -> Dict[str, Any]:
    """Encode any fleet dataclass instance to a JSON-safe dict (sorted sets, enum values)."""
    if not (is_dataclass(obj) and not isinstance(obj, type)):
        raise FleetError(f"dc_to_dict: expected a dataclass instance, got {type(obj).__name__}")
    return _encode(obj)


def dc_from_dict(cls: Type[T], data: Any, where: str = "") -> T:
    """Decode a plain dict into dataclass ``cls``.

    STRICT on unknown keys (raises :class:`FleetError` naming them, so a renamed field surfaces as a
    loud failure rather than a silently-defaulted value) and TOLERANT of missing keys (they take the
    dataclass default, so a cache file written by an older ForgeLoop still loads)."""
    label = where or cls.__name__
    if not is_dataclass(cls):
        raise FleetError(f"{label}: {cls!r} is not a dataclass")
    if not isinstance(data, dict):
        raise FleetError(f"{label}: expected an object, got {type(data).__name__}")
    hints = _field_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise FleetError(f"{label}: unknown field(s) {unknown} (known: {sorted(known)})")
    kwargs = {k: _decode(hints.get(k, Any), v, f"{label}.{k}") for k, v in data.items()}
    return cls(**kwargs)  # type: ignore[call-arg]


def _canonical_json(payload: Any) -> str:
    """Compact, key-sorted JSON — the canonical byte form fed to :func:`short_hash`."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# =============================================================================================
# Hardware
# =============================================================================================
@dataclass
class CpuInfo:
    """What we know about the CPU. Every field is best-effort; zeros mean "not detected".

    ``flags`` holds lowercase ISA feature names as the platform reports them (``avx2``,
    ``avx512f``, ``amx_tile``, ``neon``/``asimd``). It is a set because order carries no meaning and
    membership is the only query — but it serializes sorted (see :func:`_encode`)."""

    vendor: str = ""
    model: str = ""
    arch: str = ""
    physical_cores: int = 0
    logical_cores: int = 0
    base_mhz: float = 0.0
    max_mhz: float = 0.0
    l2_bytes: int = 0
    l3_bytes: int = 0
    flags: set[str] = field(default_factory=set)
    numa_nodes: int = 1

    @property
    def isa_tier(self) -> str:
        """Coarse ISA capability tier: ``amx`` > ``avx512`` > ``avx2`` > ``avx`` > ``neon`` >
        ``baseline``.

        A single ordered label instead of raw flags, because that is the granularity the rest of the
        fleet actually uses: llama.cpp ships one build per tier, prompt-processing throughput on CPU
        differs by roughly a step per tier, and the hardware fingerprint needs a value that is stable
        across kernel versions that add cosmetic flags. Highest match wins; ``neon`` is inferred from
        the flags OR from an ARM ``arch`` string, since some ARM platforms advertise ``asimd`` and
        others advertise nothing at all. This is a CAPABILITY tier, not a speed claim — an AMX-capable
        CPU with one core is still slow."""
        flags = {str(f).lower() for f in self.flags}
        if any(f.startswith("amx") for f in flags):
            return "amx"
        if any(f.startswith("avx512") for f in flags):
            return "avx512"
        if "avx2" in flags:
            return "avx2"
        if "avx" in flags:
            return "avx"
        arch = (self.arch or "").lower()
        if "neon" in flags or "asimd" in flags or arch in {"arm64", "aarch64", "armv8", "armv8l"}:
            return "neon"
        return "baseline"


@dataclass
class MemoryInfo:
    """System RAM. ``speed_mhz``/``channels`` are what the OS *claims*; ``measured_*`` is what we
    actually observed moving bytes.

    The two are never mixed. Peak theoretical bandwidth (channels x speed x width) routinely
    overstates achievable streaming bandwidth by 30-50%, and a decode-rate model fed the theoretical
    number produces confident nonsense. ``kind`` is a free-form label (``ddr4``, ``ddr5``,
    ``lpddr5``, ``unified``, ``unknown``).

    ``notes`` carries the provenance caveat for the ``measured_*`` fields in the RECORD itself, so
    it survives serialization: a pure-Python micro-benchmark reports a floor several times below
    real bandwidth, and a number read back out of a cache file a month later must still be able to
    say what kind of number it is (see :mod:`forgeloop.fleet.bandwidth`)."""

    total_bytes: int = 0
    available_bytes: int = 0
    kind: str = "unknown"
    speed_mhz: int = 0
    channels: int = 0
    measured_read_gbps: Optional[float] = None
    measured_copy_gbps: Optional[float] = None
    latency_ns: Optional[float] = None
    notes: str = ""

    @property
    def effective_bandwidth_gbps(self) -> Optional[float]:
        """The bandwidth figure the planner may use, or ``None`` if we never measured one.

        Prefers the measured streaming read, falls back to the measured copy, and otherwise returns
        ``None`` — deliberately NOT a spec-sheet estimate. Downstream, ``None`` means "you may not
        predict a decode rate from memory bandwidth; say so and rank on something you know"."""
        if self.measured_read_gbps is not None:
            return self.measured_read_gbps
        if self.measured_copy_gbps is not None:
            return self.measured_copy_gbps
        return None


@dataclass
class GpuInfo:
    """One accelerator. ``backend`` is the llama.cpp/vLLM backend that would drive it.

    ``vram_available_bytes`` is a *snapshot* — the desktop compositor, another model, or a browser
    tab can take gigabytes between detection and launch — which is why the planner keeps a headroom
    margin and why this field is excluded from the hardware fingerprint. ``unified_memory`` marks
    Apple Silicon and iGPUs, where "VRAM" is carved out of system RAM and the two must not be summed
    as if they were independent pools.

    ``notes`` is free-form provenance attached to THIS device. It exists because unified-memory
    parts have no VRAM to report at all, so their ``vram_total_bytes`` is necessarily derived from
    system RAM by a documented fraction; a derived figure that travelled without its derivation
    would be indistinguishable from a driver-reported one the moment the profile hits JSON."""

    index: int = 0
    vendor: str = ""
    name: str = ""
    backend: str = "cpu"
    vram_total_bytes: int = 0
    vram_available_bytes: int = 0
    bandwidth_gbps: Optional[float] = None
    compute_capability: str = ""
    driver_version: str = ""
    pcie_gen: int = 0
    pcie_width: int = 0
    unified_memory: bool = False
    notes: str = ""


@dataclass
class StorageInfo:
    """A filesystem location that could hold weights, plus what we measured reading from it.

    ``kind`` (``nvme``/``ssd``/``hdd``/``unknown``) drives the EXTREME_SSD feasibility gate: mmap
    streaming is merely slow on NVMe and effectively unusable on spinning rust. ``measured_*`` stays
    ``None`` unless a real read was timed; we never infer throughput from the device class."""

    path: str = ""
    kind: str = "unknown"
    filesystem: str = ""
    free_bytes: int = 0
    total_bytes: int = 0
    measured_seq_read_gbps: Optional[float] = None
    measured_rand_read_gbps: Optional[float] = None


@dataclass
class InterconnectInfo:
    """Host<->device and device<->device transfer rates, in GB/s, ``None`` when unmeasured.

    Matters only for HYBRID and multi-GPU splits, where every token pays a PCIe crossing. All three
    default to ``None`` because measuring them costs a transfer and is skipped on fast paths."""

    h2d_gbps: Optional[float] = None
    d2h_gbps: Optional[float] = None
    p2p_gbps: Optional[float] = None


@dataclass
class HardwareProfile:
    """The complete detected machine — the input to every planning decision.

    ``detected_at`` is an ISO-8601 timestamp supplied by the CALLER (this module does no I/O and
    reads no clock, which keeps it trivially testable and keeps ``to_dict`` output reproducible in
    tests). It defaults to ``""`` meaning "unknown/not stamped"."""

    cpu: CpuInfo = field(default_factory=CpuInfo)
    memory: MemoryInfo = field(default_factory=MemoryInfo)
    gpus: List[GpuInfo] = field(default_factory=list)
    storage: List[StorageInfo] = field(default_factory=list)
    interconnect: InterconnectInfo = field(default_factory=InterconnectInfo)
    os_name: str = ""
    os_version: str = ""
    detected_at: str = ""

    # -- aggregates ---------------------------------------------------------------------------
    @property
    def total_vram_bytes(self) -> int:
        """Sum of every GPU's total VRAM.

        Caveat the planner must respect: this is an upper bound on a *split* model, not on a single
        tensor, and on unified-memory devices it double-counts system RAM."""
        return sum(int(g.vram_total_bytes) for g in self.gpus)

    @property
    def available_vram_bytes(self) -> int:
        """Sum of every GPU's currently-free VRAM. A snapshot; see :class:`GpuInfo`."""
        return sum(int(g.vram_available_bytes) for g in self.gpus)

    @property
    def primary_gpu(self) -> Optional[GpuInfo]:
        """The GPU with the most total VRAM (ties broken by lowest index), or ``None`` if there are
        none. Total, not available, so the choice does not flip because a game was running."""
        if not self.gpus:
            return None
        return min(self.gpus, key=lambda g: (-int(g.vram_total_bytes), int(g.index)))

    @property
    def primary_storage(self) -> Optional[StorageInfo]:
        """The storage entry with the most free space (ties broken by declaration order), or
        ``None``. This is where a download should land, so free space is the right key."""
        if not self.storage:
            return None
        best = 0
        for i, s in enumerate(self.storage):
            if int(s.free_bytes) > int(self.storage[best].free_bytes):
                best = i
        return self.storage[best]

    # -- identity -----------------------------------------------------------------------------
    def fingerprint(self) -> str:
        """A stable 12-char id for this MACHINE, used as the cache key for expensive results.

        Hashes only immutable structure: CPU model, physical/logical core counts, ISA tier, total
        RAM, the sorted multiset of (GPU name, total VRAM), and the OS name. Everything that moves
        run to run is excluded on purpose — available RAM/VRAM, free disk, measured bandwidths, OS
        version, storage layout — because a fingerprint that changes when a browser opens turns every
        run into a cache miss. GPUs are sorted so enumeration order (which CUDA can permute) does not
        change the id.

        Honest limitation: identical fingerprints do NOT guarantee identical performance. A RAM
        upgrade at the same capacity but different speed, a driver update, a BIOS power-limit change,
        or a laptop on battery all produce the same id with different real throughput. Cached
        benchmark numbers under this key are a strong prior, not a measurement of *this* run."""
        payload = {
            "cpu_model": (self.cpu.model or "").strip(),
            "cpu_physical_cores": int(self.cpu.physical_cores),
            "cpu_logical_cores": int(self.cpu.logical_cores),
            "isa_tier": self.cpu.isa_tier,
            "ram_total_bytes": int(self.memory.total_bytes),
            "gpus": sorted([(g.name or "").strip(), int(g.vram_total_bytes)] for g in self.gpus),
            "os_name": (self.os_name or "").strip(),
        }
        return short_hash(_canonical_json(payload))

    # -- serialization ------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Plain-data form: nested dataclasses expanded, ``cpu.flags`` as a sorted list."""
        return dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        """Inverse of :meth:`to_dict`. Unknown keys raise :class:`FleetError`; missing keys default."""
        return dc_from_dict(cls, data)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "HardwareProfile":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise FleetError(f"HardwareProfile.from_json: invalid JSON ({exc})") from exc
        return cls.from_dict(data)


# =============================================================================================
# Models and quantization
# =============================================================================================
@dataclass
class QuantProfile:
    """One quantization format: how many bits it costs and how good we believe it is.

    ``bits_per_weight`` is arithmetic and trustworthy — it is what the format's block layout costs,
    and it drives the weights-size estimate. ``quality_prior`` is exactly what its name says: a
    PRIOR in [0, 1], a belief about retained quality relative to the fp16 original, NOT a measured
    evaluation. ``measured`` flips to True only when the number came from a real evaluation on real
    tasks; until then any output that ranks on ``quality_prior`` must present it as an assumption.
    ``family`` is ``float`` (f32/f16/bf16), ``k`` (k-quants), ``i`` (i-quants / importance-matrix) or
    ``legacy`` (the original q4_0-style formats)."""

    name: str = ""
    bits_per_weight: float = 0.0
    quality_prior: float = 0.0
    family: str = "k"
    measured: bool = False
    notes: str = ""


@dataclass
class ModelFile:
    """One concrete downloadable file — the level at which sizes and hashes are real.

    ``sha256`` is ``None`` until the file is verified; it is the FULL hash (never
    :func:`~forgeloop.fleet.util.short_hash`) because it is used to authenticate bytes. Sharded GGUFs
    carry 1-based ``shard_index`` with ``shard_total``."""

    repo_id: str = ""
    filename: str = ""
    size_bytes: int = 0
    sha256: Optional[str] = None
    quant: Optional[str] = None
    shard_index: Optional[int] = None
    shard_total: Optional[int] = None

    @property
    def is_sharded(self) -> bool:
        """True when this file is one part of a multi-file model (``shard_total > 1``)."""
        return self.shard_total is not None and int(self.shard_total) > 1


@dataclass
class ModelProfile:
    """The architectural facts needed to size a model, plus WHERE those facts came from.

    ``source`` is the provenance ladder, best first: ``gguf`` (read out of the file's own metadata —
    authoritative), ``config.json`` (the HF config — authoritative for architecture but says nothing
    about the quantized file's real size), ``heuristic`` (inferred from the name/size — a guess, and
    every consumer must widen its safety margins accordingly).

    ``params_active`` equals ``params_total`` for dense models and is much smaller for MoE, which is
    the entire reason MoE is interesting on small hardware: compute and per-token bandwidth scale
    with the ACTIVE parameters while capacity scales with the total. ``weights_bytes`` is the on-disk
    size of the quantized weights when known (0 = unknown, compute it from bits-per-weight)."""

    repo_id: str = ""
    architecture: str = ""
    kind: str = "dense"
    params_total: int = 0
    params_active: int = 0
    n_layers: int = 0
    n_embd: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    context_native: int = 0
    vocab_size: int = 0
    n_expert: int = 0
    n_expert_used: int = 0
    quant: str = ""
    weights_bytes: int = 0
    source: str = "heuristic"
    name: str = ""

    @property
    def is_moe(self) -> bool:
        """True for a mixture-of-experts model — either declared by ``kind`` or implied by
        ``n_expert > 1``, because some metadata sets one and not the other."""
        return self.kind == "moe" or int(self.n_expert) > 1

    @property
    def kv_head_dim(self) -> int:
        """Per-head dimension used for KV-cache sizing.

        Uses the explicit ``head_dim`` when the metadata provides one (models with a head dim that
        is not ``n_embd / n_heads`` — e.g. several MoE and MLA architectures — exist, and assuming
        otherwise under-sizes the cache). Otherwise derives ``n_embd // n_heads``, returning 0 when
        either is unknown rather than dividing by zero. A 0 here means "cannot size the KV cache",
        and the estimator must treat it as unknown, not as free."""
        if int(self.head_dim) > 0:
            return int(self.head_dim)
        if int(self.n_heads) > 0 and int(self.n_embd) > 0:
            return int(self.n_embd) // int(self.n_heads)
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelProfile":
        return dc_from_dict(cls, data)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ModelProfile":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise FleetError(f"ModelProfile.from_json: invalid JSON ({exc})") from exc
        return cls.from_dict(data)


# =============================================================================================
# Estimates, runtimes, configurations
# =============================================================================================
@dataclass
class MemoryEstimate:
    """Predicted footprint of one configuration. ESTIMATED — the benchmark stage measures the truth.

    ``weights_bytes`` + ``kv_bytes`` + ``compute_bytes`` (activations/scratch) + ``runtime_bytes``
    (the process itself, CUDA context, allocator slack) is the demand side; ``vram_bytes`` /
    ``ram_bytes`` / ``disk_bytes`` is how that demand lands on the actual pools for a given
    :class:`ExecutionMode`, and is what feasibility compares against capacity. ``total_bytes`` is
    carried explicitly rather than recomputed so a caller can record a figure that includes terms
    this dataclass does not name. ``breakdown`` holds the line items for display (``{"kv_cache":
    ..., "cuda_context": ...}``) — presentation only; never re-derive decisions from it."""

    weights_bytes: int = 0
    kv_bytes: int = 0
    compute_bytes: int = 0
    runtime_bytes: int = 0
    total_bytes: int = 0
    vram_bytes: int = 0
    ram_bytes: int = 0
    disk_bytes: int = 0
    breakdown: Dict[str, int] = field(default_factory=dict)


@dataclass
class RuntimeProfile:
    """An inference runtime we could launch (llama.cpp server, vLLM, ...) as actually found here.

    ``available`` is the honest verdict of probing this machine: the binary exists and reported a
    version. ``backends`` are the compiled-in accelerators (``cuda``, ``metal``, ``vulkan``, ...) and
    ``features`` are capability tokens the planner queries by name (``flash_attn``, ``kv_quant``,
    ``tensor_split``, ``draft_model``, ``moe_offload``). Feature detection is best-effort: an empty
    set means "we could not tell", and the planner must then avoid the flags rather than assume."""

    name: str = ""
    version: str = ""
    available: bool = False
    backends: List[str] = field(default_factory=list)
    features: set[str] = field(default_factory=set)
    binary: Optional[str] = None
    notes: str = ""

    def supports(self, feature: str) -> bool:
        """Case-insensitive membership test against ``features``.

        Case-insensitive because feature tokens are scraped from ``--help`` text and version banners
        whose capitalization is not stable across builds."""
        want = str(feature).strip().lower()
        return any(str(f).strip().lower() == want for f in self.features)


@dataclass
class InferenceConfig:
    """A fully-specified, launchable configuration — the unit the planner ranks and the benchmark
    measures.

    Defaults describe the universally-safe configuration: CPU-only (``gpu_layers=0``, hence
    ``mode=CPU_RAM``), f16 KV cache, mmap on, mlock off. That is deliberate — a default-constructed
    config must be one that would actually start on any machine, so a partially-populated config
    degrades to "slow but working" rather than "requests 40 layers on a GPU that isn't there".

    ``tensor_split`` is the per-GPU fraction list for multi-GPU splits (empty = runtime default).
    ``extra`` carries runtime-specific flags as strings and IS part of the identity of the config."""

    runtime: str = "llama.cpp"
    model_path: str = ""
    context: int = 4096
    gpu_layers: int = 0
    layers_total: int = 0
    tensor_split: List[float] = field(default_factory=list)
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    batch: int = 512
    ubatch: int = 512
    threads: int = 0
    flash_attn: bool = False
    mmap: bool = True
    mlock: bool = False
    mode: ExecutionMode = ExecutionMode.CPU_RAM
    draft_model: Optional[str] = None
    host: str = "127.0.0.1"
    port: int = 8080
    extra: Dict[str, str] = field(default_factory=dict)

    def key(self) -> str:
        """Stable 12-char id over the tuning-relevant fields — the benchmark cache key.

        The rule is simple and total: **every field except ``host`` and ``port`` is part of the
        key.** Those two are placement, not tuning — moving the same configuration to another port
        cannot change its tokens/second, and re-benchmarking because of it would waste minutes of
        the user's wall clock. Everything else can move performance and therefore must invalidate:
        ``model_path`` (different file, and different drive), ``context``/``batch``/``ubatch``
        (memory and prefill shape), ``gpu_layers``/``tensor_split``/``mode`` (where the weights
        live), the KV cache types, ``threads``, ``flash_attn``, ``mmap``/``mlock``, ``draft_model``
        (speculative decoding), and ``extra`` (arbitrary runtime flags — assumed tuning-relevant
        because we cannot know that they are not).

        If a future non-tuning field is added to this dataclass, it must be excluded here too, or
        the cache silently degrades to always-miss.

        The hash is taken over key-sorted canonical JSON, so ``extra`` insertion order does not
        change the key."""
        payload = {k: v for k, v in dc_to_dict(self).items() if k not in ("host", "port")}
        return short_hash(_canonical_json(payload))

    def to_dict(self) -> Dict[str, Any]:
        return dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InferenceConfig":
        return dc_from_dict(cls, data)


@dataclass
class PerfPrediction:
    """Expected throughput for a configuration, WITH its provenance attached.

    ``basis`` is the whole point of this record:

    * ``analytic`` — arithmetic from bandwidth and bytes-per-token. Cheap, always available, and
      systematically optimistic (it ignores sampler overhead, kernel launch latency and thermal
      behaviour). Treat as an upper bound.
    * ``measured`` — this exact configuration was run and timed on this machine.
    * ``learned``  — fitted from previous measurements on this machine/fingerprint.

    ``confidence`` in [0, 1] is a self-report, not a statistical interval. ``notes`` carries the
    reasons a reader needs to interpret the number (e.g. "bandwidth unmeasured; assumed unknown")."""

    decode_tps: float = 0.0
    prefill_tps: float = 0.0
    ttft_s: float = 0.0
    basis: str = "analytic"
    confidence: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """The measured outcome of actually running one :class:`InferenceConfig`. This is REALITY.

    ``ok`` means the run completed without error. ``sane`` is a separate, stricter verdict: the run
    completed AND its numbers are believable AND the output was not degenerate. The two are split
    because the interesting failure is the one that "succeeds" — a config that loads, emits repeated
    whitespace at 300 tok/s, and would otherwise win the ranking on speed. A result with
    ``ok=True, sane=False`` must never be promoted. ``samples`` is how many timed generations the
    numbers average over; 1 sample on a machine with other load is noisy, and the ranker should
    prefer a config with more samples when scores are close."""

    config_key: str = ""
    load_time_s: float = 0.0
    ttft_s: float = 0.0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    ram_peak_bytes: int = 0
    vram_peak_bytes: int = 0
    ok: bool = False
    sane: bool = False
    error: Optional[str] = None
    samples: int = 0


@dataclass
class Feasibility:
    """Does this configuration physically fit? ``reason`` is user-facing text for when it does not.

    ``margin_bytes`` is signed headroom: positive is spare capacity, negative is the size of the
    deficit. Keeping the magnitude (rather than just a bool) lets the planner say "3.2 GB short —
    drop to q4_K_M or halve the context" instead of "does not fit"."""

    feasible: bool = False
    reason: str = ""
    margin_bytes: int = 0


@dataclass
class Candidate:
    """One (model, configuration) option carried through generation -> ranking -> selection.

    ``score`` is the objective value under the user's :class:`Profile`; ``reasons`` are the
    human-readable factors that produced it, so the CLI can explain a choice instead of asserting
    it. ``quality_prior`` is copied up from the quantization's prior and is, as the name insists, a
    belief and not a measurement."""

    config: InferenceConfig = field(default_factory=InferenceConfig)
    model: ModelProfile = field(default_factory=ModelProfile)
    estimate: MemoryEstimate = field(default_factory=MemoryEstimate)
    prediction: PerfPrediction = field(default_factory=PerfPrediction)
    feasibility: Feasibility = field(default_factory=Feasibility)
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    quality_prior: float = 0.0


@dataclass
class UserPreference:
    """What the user asked for — the only subjective input to an otherwise mechanical pipeline.

    ``use_cases`` maps a task label (``code``, ``chat``, ``reasoning``, ``tools``, ``general``) to a
    raw weight; :meth:`normalized_use_cases` turns it into a distribution. ``context_target`` is a
    desired context window (``None`` = let the planner choose). ``allow_download`` gates network
    access, and ``allow_extreme`` gates the modes that technically run but are painfully slow
    (``EXTREME_SSD``) — off by default so nobody is handed a 0.4 tok/s endpoint by surprise."""

    profile: Profile = Profile.BALANCED
    use_cases: Dict[str, float] = field(default_factory=dict)
    context_target: Optional[int] = None
    max_disk_bytes: Optional[int] = None
    allow_download: bool = True
    allow_extreme: bool = False

    def normalized_use_cases(self) -> Dict[str, float]:
        """Use-case weights as a distribution summing to 1.0.

        Non-positive and non-finite weights are dropped (a 0 weight means "I don't care about this",
        which is the same as not listing it, and a negative weight is not a meaningful anti-goal in a
        weighted average). If nothing survives — empty dict, all zeros — the result is
        ``{"general": 1.0}``, so the ranker always has a well-formed objective and never divides by a
        zero total. Insertion order is preserved for deterministic output."""
        raw: Dict[str, float] = {}
        for k, v in self.use_cases.items():
            try:
                w = float(v)
            except (TypeError, ValueError):
                continue
            if w > 0.0 and w == w and w != float("inf"):
                raw[str(k)] = w
        total = sum(raw.values())
        if not raw or total <= 0.0:
            return {"general": 1.0}
        return {k: v / total for k, v in raw.items()}


@dataclass
class Recommendation:
    """The user-facing answer: one model+quant, why it was chosen, and what it will cost.

    ``capability`` maps use-case labels to expected competence in [0, 1] and is a PRIOR sourced from
    the catalog, not a benchmark run on this machine. ``why`` and ``caveats`` are both required in
    spirit: a recommendation with no caveats is either a perfect fit or an unexamined one, and the
    fleet's output is supposed to let the user disagree with it on the evidence.

    ``reference`` is the string a user (or ForgeLoop) can hand straight to ``fleet plan`` /
    ``fleet serve``: a repository the hub stage can resolve, e.g. ``Qwen/Qwen3-4B-GGUF``. It is a
    SEPARATE field from ``model_id`` because they are different namespaces — ``model_id`` is the
    catalog's own short id (``qwen3-4b``), which the hub has never heard of. Printing the catalog id
    as the next command produced an HTTP 401 against a repository that does not exist, which is a
    recommendation that cannot be acted on. Empty means the catalog row carried no GGUF repo."""

    model_id: str = ""
    display_name: str = ""
    reference: str = ""
    quant: str = ""
    score: float = 0.0
    capability: Dict[str, float] = field(default_factory=dict)
    expected: PerfPrediction = field(default_factory=PerfPrediction)
    estimate: MemoryEstimate = field(default_factory=MemoryEstimate)
    why: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)


__all__ = [
    "FleetError",
    "ExecutionMode", "Profile",
    "CpuInfo", "MemoryInfo", "GpuInfo", "StorageInfo", "InterconnectInfo", "HardwareProfile",
    "QuantProfile", "ModelFile", "ModelProfile",
    "MemoryEstimate", "RuntimeProfile", "InferenceConfig", "PerfPrediction", "BenchmarkResult",
    "Feasibility", "Candidate", "UserPreference", "Recommendation",
    "dc_to_dict", "dc_from_dict",
]
