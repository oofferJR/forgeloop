"""Runtime adapters — the one interface between the fleet planner and a real inference server.

Everything upstream of this file (hardware detection, model resolution, memory estimation,
candidate ranking) speaks in :class:`~forgeloop.fleet.types.InferenceConfig`: an abstract,
runtime-agnostic description of "load THIS file with THIS many GPU layers, THIS context, THIS KV
cache type". Everything downstream is a specific server with a specific argv, a specific health
endpoint and a specific way of dying. A ``RuntimeAdapter`` is the translator, and it is deliberately
small — seven methods — because the planner must never grow a ``if runtime == "llama.cpp"`` branch.

**The mechanism.** An adapter answers seven questions about one runtime:

  ``detect()``        Is it installed here, which build, and what can that build DO? Returns a
                      :class:`~forgeloop.fleet.types.RuntimeProfile` — the honest verdict of
                      probing this machine, including ``available=False`` when it is absent.
  ``supports()``      Can THIS build run THIS model in THIS configuration? Returns
                      ``(bool, reason)`` so the planner can drop a candidate *and say why*.
  ``build_command()`` The exact argv. Pure, no I/O, no side effects — so it is trivially testable
                      and a user can copy the printed command and run it themselves.
  ``launch()``        Start the process, wait until it actually serves, or raise
                      :class:`LaunchError` carrying the log tail and a machine-readable ``kind``.
  ``stop()``          Terminate, wait, kill. Must be safe to call twice and on a dead process.
  ``health()``        Is it still serving right now?
  ``metrics()``       Whatever the server will tell us about itself (best-effort, ``{}`` is fine).

**Why capability DETECTION is the load-bearing idea.** llama.cpp gains and renames flags every few
weeks; a fleet that hardcodes ``--flash-attn`` will one day hand an unknown flag to a six-month-old
build, which exits with a usage error, and the user sees "the fleet is broken" for a feature they
did not ask for. So adapters are required to discover what their binary supports (llama.cpp parses
``--help``; see :mod:`forgeloop.fleet.runtimes.llamacpp`) and to emit only flags that build actually
accepts, recording everything they had to leave out in a ``dropped`` list the CLI can surface. The
contract is: *a config the fleet cannot express on this build degrades loudly, never silently.*

**The stub adapters are not decoration.** ``mlx``, ``ollama``, ``vllm`` and ``exllama`` are
registered here and return ``RuntimeProfile(available=False, notes="not implemented yet")``. They
exist to prove the interface is general (each one's docstring names the concrete work it would
need) and — more importantly — so that "ForgeLoop does not support vLLM yet" is a *value in the
registry* the CLI can print, rather than a KeyError. They never pretend to work: every mutating
method raises :class:`LaunchError` with ``kind="not_implemented"``.

**Honest limitations.**

* ``detect()`` is best-effort and can be wrong in the conservative direction. A binary that is
  present but not executable by this user, or one whose ``--help`` we cannot parse, reports fewer
  capabilities than it has. The result is a slower or less-featured launch, never a broken one.
* ``metrics()`` returns whatever the server exposes and nothing more. It does not sample the GPU
  and it never estimates: an absent number is absent, not zero.
* Nothing here measures performance. Adapters launch; :mod:`forgeloop.fleet.bench` measures.
* ``RuntimeHandle`` holds a live ``subprocess.Popen`` and is therefore NOT serializable. Persisting
  a running server across ForgeLoop invocations (a daemon/attach mode) is deliberately out of
  scope: this package starts servers it can also stop.

PURE STDLIB. Importing this module runs no detection, spawns no process and opens no socket, so it
is safe on a machine with no runtime installed at all.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

from forgeloop.fleet.types import FleetError, InferenceConfig, ModelProfile, RuntimeProfile

# =============================================================================================
# Failure kinds
#
# A LaunchError carries a machine-readable `kind` because the recovery ladder upstream reacts
# differently to each: OOM means "re-plan with fewer GPU layers or a smaller context", an
# unsupported quant means "pick a different file", a missing binary means "tell the user to install
# llama.cpp" — and none of those are recoverable by retrying the same command.
#
# These are plain string constants rather than an Enum on purpose: they are also written into JSON
# recovery logs, and a str constant round-trips through JSON without a decode step.
# =============================================================================================
KIND_UNKNOWN: str = "unknown"
"""We could not classify the failure. The log tail is all the caller (and the user) gets."""

KIND_OOM: str = "oom"
"""Out of memory — VRAM or system RAM. Recoverable: fewer GPU layers, smaller context, harsher KV."""

KIND_UNKNOWN_ARCH: str = "unknown_arch"
"""The build does not know this model architecture. Recoverable only by a newer build or a
different model — never by re-running the same command."""

KIND_UNSUPPORTED_QUANT: str = "unsupported_quant"
"""The build cannot read this quantization (too new, or a backend that lacks the kernel)."""

KIND_LOAD_FAILED: str = "load_failed"
"""The model file was found but could not be loaded (corrupt, truncated, wrong shard set)."""

KIND_MODEL_MISSING: str = "model_missing"
"""The path in the config does not exist. Caught before we spawn anything."""

KIND_BINARY_MISSING: str = "binary_missing"
"""No runtime binary found. Detection already said so; launching anyway is the caller's bug."""

KIND_PORT_IN_USE: str = "port_in_use"
"""The chosen port was taken between picking it and binding it. Recoverable: pick another."""

KIND_TIMEOUT: str = "timeout"
"""The process is alive but did not start serving within the deadline. Often a huge model still
loading from a cold page cache — the caller may retry with a longer deadline."""

KIND_CRASHED: str = "crashed"
"""The process exited before it started serving, for a reason we could not classify further."""

KIND_NOT_IMPLEMENTED: str = "not_implemented"
"""A stub adapter was asked to do something real."""

ALL_KINDS: Tuple[str, ...] = (
    KIND_UNKNOWN, KIND_OOM, KIND_UNKNOWN_ARCH, KIND_UNSUPPORTED_QUANT, KIND_LOAD_FAILED,
    KIND_MODEL_MISSING, KIND_BINARY_MISSING, KIND_PORT_IN_USE, KIND_TIMEOUT, KIND_CRASHED,
    KIND_NOT_IMPLEMENTED,
)

#: How many trailing log lines a :class:`LaunchError` quotes. Enough to contain a CUDA error plus
#: the llama.cpp line that preceded it; short enough not to bury the message it is attached to.
LOG_TAIL_LINES: int = 20

#: Cap on how many bytes we read off the end of a log to find those lines. A server that has been
#: running for hours can produce a very large log and we must never load it into memory whole.
LOG_TAIL_BYTES: int = 64 * 1024


class LaunchError(FleetError):
    """A runtime failed to start, WITH the context a human needs to understand why.

    The entire reason this class exists is the failure mode it forbids: a user runs
    ``forgeloop fleet serve``, a CUDA assertion scrolls past inside a subprocess, and ForgeLoop prints
    ``CalledProcessError: returncode 1``. That is unactionable. So a ``LaunchError`` always carries

    * ``kind``       — one of the ``KIND_*`` constants above, for the recovery ladder;
    * ``log_tail``   — the last lines the server actually printed, for the human;
    * ``command``    — the argv we ran, so the user can reproduce it by hand;
    * ``returncode`` — the exit status, or ``None`` if the process was still alive (a timeout).

    ``str(err)`` renders the message followed by the indented log tail, because in practice the
    tail *is* the diagnosis. Subclass of :class:`~forgeloop.fleet.types.FleetError` so a caller
    that only wants "the fleet could not do it" still catches exactly one thing.

    Note on granularity: ``kind`` is the ADAPTER's own coarse summary, drawn from the ``KIND_*``
    vocabulary above, and it is deliberately self-contained so this subpackage has no dependency on
    the planner. The recovery ladder wants a finer split (host OOM and device OOM call for
    different shrinking moves) and gets it by re-reading the raw text with
    ``forgeloop.fleet.recovery.classify_failure("\\n".join(err.log_tail))`` — which is why the log
    tail travels on the exception rather than being consumed and discarded here."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = KIND_UNKNOWN,
        log_tail: Sequence[str] = (),
        command: Sequence[str] = (),
        returncode: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind if kind in ALL_KINDS else KIND_UNKNOWN
        self.log_tail: List[str] = [str(line).rstrip("\r\n") for line in log_tail]
        self.command: List[str] = [str(c) for c in command]
        self.returncode = returncode

    def __str__(self) -> str:
        parts = [self.message]
        if self.returncode is not None:
            parts.append(f"(exit code {self.returncode})")
        head = " ".join(parts)
        if not self.log_tail:
            return head
        tail = "\n".join(f"    {line}" for line in self.log_tail)
        return f"{head}\n  last {len(self.log_tail)} log line(s):\n{tail}"


# =============================================================================================
# Cache root
#
# The fleet's on-disk layout is owned by forgeloop.fleet.cache. The runtimes package needs exactly
# one thing from it — somewhere to put launch logs — so it delegates rather than inventing a
# second layout, and keeps a minimal local fallback for the case where this subpackage is imported
# without the rest of the fleet available.
# =============================================================================================
def fleet_home() -> Path:
    """The fleet's cache root, honoring ``FORGELOOP_HOME``. Pure: nothing is created.

    Delegates to :func:`forgeloop.fleet.cache.cache_root`, which owns the platform-specific rules
    (``%LOCALAPPDATA%`` on Windows, ``~/Library/Application Support`` on macOS, ``~/.forgeloop``
    otherwise) — one layout for the whole package, so a user looking for their launch logs finds
    them next to their benchmark cache. The guarded fallback to ``$FORGELOOP_HOME/fleet`` or
    ``~/.forgeloop/fleet`` exists only so that importing this subpackage on its own cannot fail on
    an unrelated module; it is the same answer on Linux and the documented default everywhere.

    Read at call time, never at import, so a test can point ``FORGELOOP_HOME`` at a tmp_path and get
    a fully isolated fleet without reloading anything."""
    try:
        from forgeloop.fleet.cache import cache_root
    except ImportError:
        root = os.environ.get("FORGELOOP_HOME", "").strip()
        base = Path(root).expanduser() if root else Path.home() / ".forgeloop"
        return base / "fleet"
    return cache_root()


def fleet_cache_dir(*parts: str) -> Path:
    """:func:`fleet_home` joined with ``parts``, created if missing, returned.

    Best-effort: if the directory cannot be created (read-only home, sandbox), the path is still
    returned and the *write* will fail with a real OSError naming the real path. Swallowing the
    mkdir error here and failing later with a clearer message beats failing here with a stack
    trace from a directory the user never asked about."""
    path = fleet_home().joinpath(*parts)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def tail_lines(path: Optional[Path], lines: int = LOG_TAIL_LINES) -> List[str]:
    """Last ``lines`` non-empty lines of a log file; ``[]`` if unreadable or absent.

    Reads at most :data:`LOG_TAIL_BYTES` from the end (seek-from-end, not a full read) so tailing a
    multi-gigabyte server log costs one seek. Decodes with ``errors="replace"``: llama.cpp emits
    progress bars and occasionally raw driver bytes, and a UnicodeDecodeError while reporting
    another error would replace a useful diagnosis with a useless one. Never raises."""
    if not path:
        return []
    try:
        p = Path(path)
        size = p.stat().st_size
        with p.open("rb") as fh:
            if size > LOG_TAIL_BYTES:
                fh.seek(size - LOG_TAIL_BYTES)
                fh.readline()  # discard the partial first line
            raw = fh.read()
    except OSError:
        return []
    text = raw.decode("utf-8", errors="replace")
    out = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]
    return out[-lines:] if lines > 0 else out


# =============================================================================================
# Handle
# =============================================================================================
@dataclass
class RuntimeHandle:
    """A running server process plus everything needed to talk to it, watch it, and kill it.

    Deliberately NOT serializable: ``popen`` is a live OS object. The fleet starts servers it can
    also stop, and a handle that outlived the Python process that created it would be a lie — the
    pid may have been recycled by then.

    ``base_url`` is the server ROOT (``http://127.0.0.1:11455``). The OpenAI-compatible surface
    lives under :attr:`openai_base_url` (``.../v1``), which is what
    :mod:`forgeloop.providers.openai_compatible` and ``configs/models.fleet.yaml`` want, while
    llama.cpp's own endpoints (``/health``, ``/metrics``, ``/completion``) hang off the root.

    ``ready_at`` is stamped by :meth:`RuntimeAdapter.launch` the moment the health probe first
    succeeds, so ``ready_at - started_at`` is a real measured load time (cold page cache included)
    rather than an estimate. It stays ``None`` if the handle was built without a readiness wait."""

    pid: int = 0
    popen: Any = None
    base_url: str = ""
    config: InferenceConfig = field(default_factory=InferenceConfig)
    log_path: Optional[Path] = None
    started_at: float = 0.0
    ready_at: Optional[float] = None
    command: List[str] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def openai_base_url(self) -> str:
        """The OpenAI-compatible base (``{base_url}/v1``) — what a provider config should use."""
        return f"{self.base_url.rstrip('/')}/v1"

    @property
    def load_time_s(self) -> Optional[float]:
        """Measured seconds from spawn to first successful health probe, or ``None``.

        ``None`` means "not measured", never 0.0 — a zero-second load is not a thing, and a caller
        that averages this must be able to tell an unmeasured handle from an instant one."""
        if self.ready_at is None or not self.started_at:
            return None
        return max(0.0, float(self.ready_at) - float(self.started_at))

    @property
    def alive(self) -> bool:
        """Is the child process still running? ``False`` if there is no process object.

        Cheap and non-blocking (``Popen.poll``). This is *liveness*, not *readiness*: a process
        that is alive but still loading a 40 GB model answers ``True`` here and ``False`` from
        :meth:`RuntimeAdapter.health`."""
        if self.popen is None:
            return False
        try:
            return self.popen.poll() is None
        except Exception:  # a fake/closed Popen must never take down a status print
            return False

    def log_tail(self, lines: int = LOG_TAIL_LINES) -> List[str]:
        """Last ``lines`` non-empty lines of this server's log. ``[]`` if there is no log."""
        return tail_lines(self.log_path, lines)

    def describe(self) -> str:
        """One line for the CLI: ``pid 12345  http://127.0.0.1:11455  (running)``."""
        state = "running" if self.alive else "stopped"
        return f"pid {self.pid}  {self.base_url}  ({state})"


# =============================================================================================
# The interface
# =============================================================================================
class RuntimeAdapter(ABC):
    """Base class for every runtime the fleet can drive. Subclasses implement seven methods.

    Instances are cheap and stateless-ish: they may CACHE a detection result (probing a binary costs
    two subprocess spawns) but must hold no launched state — that is what :class:`RuntimeHandle`
    is for, and it is returned to the caller rather than stored, so one adapter can supervise
    several servers and a caller can stop a server with a freshly-constructed adapter.

    Implementations must not raise for "not installed": that is a
    :class:`~forgeloop.fleet.types.RuntimeProfile` with ``available=False``, because absence is a
    normal state on most machines and the planner needs to reason about it, not catch it."""

    #: Registry key and the value that appears in ``InferenceConfig.runtime``.
    name: str = ""

    #: Human-facing one-liner naming this runtime, for the server line ``forgeloop fleet scan`` and
    #: ``forgeloop doctor`` print. (There is no ``fleet runtimes`` subcommand; the runtime section of
    #: ``scan`` is where a user sees this.)
    description: str = ""

    # -- discovery ----------------------------------------------------------------------------
    @abstractmethod
    def detect(self) -> RuntimeProfile:
        """Probe this machine for the runtime. Never raises for absence; returns the honest verdict.

        A profile with ``available=False`` and a ``notes`` string explaining what we looked for is
        the correct answer on a machine without the runtime. ``features`` must be *detected*, not
        assumed; an empty set means "we could not tell" and forces the planner to avoid optional
        flags entirely."""

    @abstractmethod
    def supports(self, model: ModelProfile, config: InferenceConfig) -> Tuple[bool, str]:
        """Can this build run this model in this configuration?

        Returns ``(ok, reason)``. ``reason`` is user-facing text and is REQUIRED to be non-empty
        when ``ok`` is False. It MAY also be non-empty when ``ok`` is True, in which case it is a
        caveat ("architecture not in the known-good list; the loader will decide") — the planner
        should carry it into ``Candidate.reasons`` rather than discard it."""

    # -- launching ----------------------------------------------------------------------------
    @abstractmethod
    def build_command(self, config: InferenceConfig) -> List[str]:
        """The exact argv this adapter would spawn. PURE: no I/O, no process, no mutation.

        Purity is the point — this is the method the CLI prints so a user can reproduce a launch by
        hand, and the method the tests can exhaust against canned capability sets without a binary
        anywhere on the machine."""

    @abstractmethod
    def launch(self, config: InferenceConfig) -> RuntimeHandle:
        """Start the server and return only once it actually serves requests.

        Raises :class:`LaunchError` (with ``kind`` and the log tail) on any failure, including a
        readiness timeout. Implementations must redirect the child's stdout/stderr to a file rather
        than a pipe: a pipe nobody drains will fill its OS buffer and deadlock a chatty loader."""

    @abstractmethod
    def stop(self, handle: RuntimeHandle) -> None:
        """Terminate, wait, then kill. Idempotent, and safe on an already-dead process.

        Must never raise for "already gone" — ``stop`` is called from cleanup paths, including
        while another exception is propagating, and an exception there would mask the real one."""

    # -- observation --------------------------------------------------------------------------
    @abstractmethod
    def health(self, handle: RuntimeHandle) -> bool:
        """Is the server answering right now? A bool, never an exception. Cheap enough to poll."""

    @abstractmethod
    def metrics(self, handle: RuntimeHandle) -> Dict[str, Any]:
        """Whatever the server reports about itself. ``{}`` when it reports nothing.

        Best-effort by contract: keys are runtime-specific, absent numbers are ABSENT (no zeros
        standing in for unknowns), and no value here is ever fabricated or estimated."""

    # -- shared conveniences ------------------------------------------------------------------
    def profile(self) -> RuntimeProfile:
        """:meth:`detect` with a per-instance memo. Detection costs subprocess spawns; the planner
        asks repeatedly while ranking candidates and must not pay twice."""
        cached = getattr(self, "_profile_cache", None)
        if cached is None:
            cached = self.detect()
            self._profile_cache = cached
        return cached

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"<{type(self).__name__} name={self.name!r}>"


# =============================================================================================
# Stubs
#
# Registered, honest, and inert. Each one documents the concrete work implementing it would take,
# so the next person can see that the interface above is genuinely general rather than
# llama.cpp-shaped — and so the CLI can print "vllm: not implemented yet" from data.
# =============================================================================================
class _StubAdapter(RuntimeAdapter):
    """Shared body for the not-yet-implemented adapters.

    ``detect()`` returns ``available=False, notes="not implemented yet"`` — the same shape a
    *missing* runtime produces, but with a different reason, and the distinction is preserved in
    ``notes`` so the CLI can say "ForgeLoop has no vLLM adapter" instead of "vLLM is not installed"
    (which might be false and would send the user off to install something that would not help).

    Every mutating method raises :class:`LaunchError` with ``kind="not_implemented"``. There is no
    partial implementation and no best-effort guess: a stub that half-works is worse than one that
    refuses, because the planner would rank its imaginary configuration against real ones."""

    #: What this adapter would have to learn to become real. Printed by the CLI.
    todo: str = ""

    def detect(self) -> RuntimeProfile:
        return RuntimeProfile(name=self.name, available=False, notes="not implemented yet")

    def supports(self, model: ModelProfile, config: InferenceConfig) -> Tuple[bool, str]:
        return False, f"the {self.name} runtime adapter is not implemented yet"

    def _refuse(self, verb: str) -> LaunchError:
        return LaunchError(
            f"cannot {verb}: the {self.name} runtime adapter is not implemented yet"
            + (f" ({self.todo})" if self.todo else ""),
            kind=KIND_NOT_IMPLEMENTED,
        )

    def build_command(self, config: InferenceConfig) -> List[str]:
        raise self._refuse("build a command")

    def launch(self, config: InferenceConfig) -> RuntimeHandle:
        raise self._refuse("launch")

    def stop(self, handle: RuntimeHandle) -> None:
        """A stub can never have launched anything, so stopping is a no-op rather than an error.

        Asymmetric with the other methods on purpose: ``stop`` runs in cleanup paths and must be
        the one method that is always safe to call."""
        return None

    def health(self, handle: RuntimeHandle) -> bool:
        return False

    def metrics(self, handle: RuntimeHandle) -> Dict[str, Any]:
        return {}


class MlxAdapter(_StubAdapter):
    """Apple MLX — the right runtime on Apple Silicon, where unified memory changes the arithmetic.

    Not implemented because it inverts an assumption the rest of the fleet currently makes: there
    is no VRAM/RAM split to divide layers across, so ``gpu_layers`` is meaningless and the
    feasibility stage would need a unified-memory branch (``GpuInfo.unified_memory`` already exists
    for it). Implementing it means: find ``mlx_lm.server``, map ``context``/``batch`` onto its
    flags, and resolve models to MLX-format repos rather than GGUF."""

    name = "mlx"
    description = "Apple MLX server (Apple Silicon, unified memory)"
    todo = "needs MLX-format model resolution and a unified-memory feasibility branch"


class OllamaAdapter(_StubAdapter):
    """Ollama — a model manager that owns its own server, daemon and model store.

    Not implemented because it does not fit ``build_command`` cleanly: tuning is expressed in a
    Modelfile and per-request options, not argv, and the daemon is usually already running and not
    ours to stop. Implementing it means: talk to ``/api/tags`` for detection, translate an
    ``InferenceConfig`` into ``num_gpu``/``num_ctx`` options, and make ``stop()`` a no-op for a
    daemon we did not start (a handle would need an ``owned`` flag)."""

    name = "ollama"
    description = "Ollama daemon (manages its own model store)"
    todo = "needs Modelfile/options translation and a not-ours-to-stop handle mode"


class VllmAdapter(_StubAdapter):
    """vLLM — the throughput runtime for multi-request serving on datacenter GPUs.

    Not implemented because its strengths are orthogonal to what the fleet currently optimizes:
    vLLM wants full-GPU residency and paged attention across concurrent requests, and has no
    hybrid CPU-offload story, so most of the candidate space the planner enumerates is
    unrepresentable. Implementing it means: detect the python module rather than a binary, map
    ``context``->``--max-model-len`` and ``tensor_split``->``--tensor-parallel-size``, and resolve
    models to safetensors repos instead of GGUF."""

    name = "vllm"
    description = "vLLM OpenAI server (high-throughput, full-GPU)"
    todo = "needs safetensors model resolution and a concurrency-aware candidate space"


class ExllamaAdapter(_StubAdapter):
    """ExLlamaV2/V3 — EXL2 quantization, typically the fastest single-GPU decode for its bitrate.

    Not implemented because EXL2 is a different quantization family with its own bits-per-weight
    ladder, so :class:`~forgeloop.fleet.types.QuantProfile` would need EXL2 entries before the
    ranker could compare an EXL2 candidate against a GGUF one honestly. Implementing it means:
    detect the python module, add the quant family, and drive TabbyAPI (or the bundled example
    server) for an OpenAI-compatible surface."""

    name = "exllama"
    description = "ExLlamaV2/V3 via TabbyAPI (EXL2 quantization)"
    todo = "needs EXL2 quant profiles before its candidates can be ranked against GGUF ones"


# =============================================================================================
# Registry
# =============================================================================================
#: name -> adapter class. The llama.cpp entry is registered by
#: :mod:`forgeloop.fleet.runtimes.llamacpp` at import time (see :func:`_ensure_builtins`), which is
#: what keeps this module free of any dependency on a concrete adapter.
REGISTRY: Dict[str, Type[RuntimeAdapter]] = {}

#: Spellings users and configs actually type, mapped to canonical registry keys. ``models.yaml``
#: says ``llama.cpp``; a CLI user types ``llamacpp``; a path-derived name is ``llama_cpp``. All
#: three must resolve, and resolving them here means no other module needs to normalize.
ALIASES: Dict[str, str] = {
    "llamacpp": "llama.cpp",
    "llama_cpp": "llama.cpp",
    "llama-cpp": "llama.cpp",
    "llama": "llama.cpp",
    "llama-server": "llama.cpp",
    "llama_server": "llama.cpp",
    "gguf": "llama.cpp",
    "vLLM": "vllm",
    "exllamav2": "exllama",
    "exllamav3": "exllama",
    "tabbyapi": "exllama",
}

_BUILTINS_LOADED = False


def register_adapter(cls: Type[RuntimeAdapter]) -> Type[RuntimeAdapter]:
    """Register an adapter class under its ``name``. Usable as a decorator; returns ``cls``.

    Re-registering the same name is allowed and replaces the entry — module reloads during
    development must not raise, and an out-of-tree adapter deliberately overriding a builtin is a
    legitimate (if unusual) thing to want. A class with an empty ``name`` is a wiring bug and
    raises."""
    key = (getattr(cls, "name", "") or "").strip()
    if not key:
        raise FleetError(f"register_adapter: {cls!r} has no name")
    REGISTRY[key] = cls
    return cls


def _ensure_builtins() -> None:
    """Import the concrete adapters so they self-register. Idempotent, and deliberately LAZY.

    ``llamacpp`` imports ``base``; if ``base`` imported ``llamacpp`` at module scope the cycle
    would break both. Deferring the import into the lookup functions keeps the dependency
    one-directional while still making ``get_adapter("llama.cpp")`` work for a caller that imported
    nothing but this module. Importing the adapter module has no side effects beyond registration —
    it does not probe the machine."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True  # set first: a failed import must not retry on every lookup
    for stub in (MlxAdapter, OllamaAdapter, VllmAdapter, ExllamaAdapter):
        REGISTRY.setdefault(stub.name, stub)
    from forgeloop.fleet.runtimes import llamacpp  # noqa: F401  (import registers the adapter)


def canonical_name(name: str) -> str:
    """Normalize a runtime name: strip, lowercase-fold through :data:`ALIASES`, or return as given.

    Case-insensitive on the alias lookup only. An unknown name is returned unchanged so the caller
    can report the string the user actually typed."""
    raw = str(name or "").strip()
    if raw in REGISTRY:
        return raw
    lowered = raw.lower()
    if lowered in ALIASES:
        return ALIASES[lowered]
    if raw in ALIASES:
        return ALIASES[raw]
    return lowered if lowered in REGISTRY else raw


def get_adapter(name: str) -> RuntimeAdapter:
    """Instantiate the adapter registered under ``name`` (aliases accepted).

    Raises :class:`~forgeloop.fleet.types.FleetError` naming the known runtimes if there is no such
    adapter. Note that a *stub* adapter is a successful lookup — "registered" means the fleet knows
    the name, not that the runtime works here. Ask the returned adapter's ``detect()`` for that."""
    _ensure_builtins()
    key = canonical_name(name)
    cls = REGISTRY.get(key)
    if cls is None:
        known = ", ".join(available_adapters())
        raise FleetError(f"unknown runtime {name!r} (known runtimes: {known})")
    return cls()


def available_adapters() -> List[str]:
    """Sorted names of every REGISTERED adapter — including the stubs.

    "Available" here means "the fleet has an adapter class for it", not "it works on this machine".
    That is a real distinction and the naming is admittedly a compromise (the name is fixed by the
    package contract): for the machine question, call :func:`detect_all` or each adapter's
    ``detect()``, which is the only thing that touches the box."""
    _ensure_builtins()
    return sorted(REGISTRY)


def detect_all() -> List[RuntimeProfile]:
    """Probe every registered runtime and return their profiles, sorted available-first then by name.

    This DOES touch the machine (subprocess spawns), unlike everything else in the registry API.
    An adapter whose ``detect()`` raises — which the contract forbids, but a third-party adapter may
    still do — is reported as unavailable with the exception text in ``notes`` rather than taking
    the whole listing down with it."""
    out: List[RuntimeProfile] = []
    for key in available_adapters():
        try:
            out.append(get_adapter(key).detect())
        except Exception as exc:  # a broken adapter must not hide the working ones
            out.append(RuntimeProfile(name=key, available=False, notes=f"detect() failed: {exc}"))
    out.sort(key=lambda p: (not p.available, p.name))
    return out


def now() -> float:
    """Wall-clock seconds. One indirection so launch/bench timing can be faked in tests.

    ``time.time`` rather than ``perf_counter`` because these timestamps are stored on a handle and
    compared against other wall-clock stamps; the monotonic clock is used *inside* the polling
    loops where only differences matter."""
    return time.time()


__all__ = [
    "ALIASES", "ALL_KINDS", "LOG_TAIL_BYTES", "LOG_TAIL_LINES", "REGISTRY",
    "KIND_BINARY_MISSING", "KIND_CRASHED", "KIND_LOAD_FAILED", "KIND_MODEL_MISSING",
    "KIND_NOT_IMPLEMENTED", "KIND_OOM", "KIND_PORT_IN_USE", "KIND_TIMEOUT",
    "KIND_UNKNOWN", "KIND_UNKNOWN_ARCH", "KIND_UNSUPPORTED_QUANT",
    "LaunchError", "RuntimeAdapter", "RuntimeHandle",
    "ExllamaAdapter", "MlxAdapter", "OllamaAdapter", "VllmAdapter",
    "available_adapters", "canonical_name", "detect_all", "fleet_cache_dir", "fleet_home",
    "get_adapter", "now", "register_adapter", "tail_lines",
]
