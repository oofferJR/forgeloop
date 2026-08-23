"""Sessions — the lifecycle a caller actually uses: reference in, working local endpoint out.

Everything else in :mod:`forgeloop.fleet` is a stage. This is the thing you call::

    with session.start("Qwen/Qwen3-8B-GGUF") as s:
        provider = OpenAICompatibleProvider(model="fleet", base_url=s.openai_base_url)

and between those two lines ForgeLoop profiled the machine, resolved the reference to concrete
files, computed what fits, ranked the candidates, made sure the weights are on disk, launched a
server, waited for it to actually answer, and — if it did not — diagnosed the failure, shrank the
configuration and tried again.

**The four things this module owns, and nothing else does.**

1. **Presence.** A plan names a file; a launch needs a path. :func:`ensure_model` is the bridge:
   an absolute path that exists is used as-is, a repo-relative filename is looked for in the
   Hugging Face cache and in the fleet's own model directory, and only then — with permission, and
   never when offline — is anything downloaded. The order matters more than it looks: the single
   most common way a local-model tool wastes a user's evening is re-downloading 20 GB they already
   have under a different cache layout.

2. **Retry that is not a loop.** A launch failure is diagnosed
   (:func:`forgeloop.fleet.recovery.diagnose` reads the server's own log tail), and the diagnosis
   either has a ladder rung or it does not. Out of VRAM has one: shrink, retry, and *tell the user
   what changed and why*, which is what :func:`forgeloop.fleet.recovery.format_recovery` renders
   and what :attr:`Session.recovery_log` carries. A missing binary does not have one: that is a
   terminal failure, and retrying it six times is a worse experience than failing once with
   instructions. Attempts are bounded twice over — by :data:`DEFAULT_MAX_LAUNCH_ATTEMPTS` here and
   by the ladder's own budget — so the loop cannot run away even if a rung stops helping.

3. **The URL shape the provider wants.** :attr:`Session.openai_base_url` ends in ``/v1``.
   :mod:`forgeloop.providers.openai_compatible` builds its endpoint as
   ``{base_url}/chat/completions``, so a base without the ``/v1`` produces a 404 that looks like a
   dead server. This is stated here, tested in ``tests/test_fleet_session.py``, and delegated to
   :attr:`~forgeloop.fleet.runtimes.base.RuntimeHandle.openai_base_url` so there is exactly one
   place that knows it.

4. **Status that distinguishes measured from estimated.** :meth:`Session.status` reports a decode
   rate with a ``basis`` field: ``"measured"`` when a benchmark ran in this session,
   ``"estimated"`` when the number is the planner's arithmetic, ``"unknown"`` when there is
   neither. Context occupancy and memory come from the running process — the server's own metrics
   endpoint and an OS memory sample — and any figure the machine would not give us is ``None``,
   never 0. A status line that prints "0 GB VRAM" for a model on a graphics card is worse than one
   that prints "?".

**What a Session is not.** It is not serializable and it does not survive the process: it holds a
live child process, and the only honest way to hold one is to also be able to stop it. A daemon or
attach mode is deliberately out of scope (see :mod:`forgeloop.fleet.runtimes.base`). It is also not
a connection pool — it starts one server, and concurrency is the server's business.

**Honest limitations.**

* ``status().decode_tps`` is the planner's estimate until something measures it. Passing
  ``autotune_budget_s`` is what turns it into a measurement; without that, the number is arithmetic
  and says so.
* Context occupancy is read from llama.cpp's ``kv_cache_usage_ratio``, which is the fraction of the
  allocated cache in use across all slots. On a build that does not export metrics it is ``None``.
* The memory sample is a point-in-time reading of the child process (and of the GPU via
  ``nvidia-smi`` where available), not a peak. :mod:`forgeloop.fleet.bench` is what records peaks,
  and only for the window it was measuring.
* Recovery reacts to what the server PRINTED. A runtime that dies silently classifies as
  ``UNKNOWN`` and gets the generic ladder, which is the right conservative behaviour and is also
  the reason the log tail travels on every :class:`~forgeloop.fleet.runtimes.base.LaunchError`.

PURE STDLIB.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet import autotune as autotune_mod
from forgeloop.fleet import bench as bench_mod
from forgeloop.fleet import cache as cache_mod
from forgeloop.fleet import download as download_mod
from forgeloop.fleet import memory as memory_mod
from forgeloop.fleet import plan as plan_mod
from forgeloop.fleet import quant as quant_mod
from forgeloop.fleet import recovery as recovery_mod
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.runtimes.base import LaunchError, RuntimeHandle
from forgeloop.fleet.types import (
    BenchmarkResult,
    FleetError,
    InferenceConfig,
    ModelFile,
    UserPreference,
)
from forgeloop.fleet.util import fmt_bytes, fmt_tps, human_duration

__all__ = [
    "DEFAULT_MAX_LAUNCH_ATTEMPTS",
    "Session",
    "SessionStatus",
    "ensure_model",
    "start",
]

#: How many times a launch may be retried with a shrunk configuration. The ladder itself allows
#: more rungs (``recovery.MAX_RECOVERY_ATTEMPTS``); this is the session's own, tighter bound,
#: because every attempt costs a full model load and four failed loads of a 30 GB model is several
#: minutes of a user watching nothing happen. Four attempts covers the common case — a context
#: halving, a KV quantization and a layer shed — and gives up honestly after that.
DEFAULT_MAX_LAUNCH_ATTEMPTS: int = 4

#: Prometheus metric names llama.cpp exposes for decode rate, in preference order, with the
#: ``llamacpp:`` prefix already stripped by :func:`forgeloop.fleet.runtimes.llamacpp.parse_prometheus`.
#: A build that exposes none of them yields ``None`` — this list is a lookup, never a fallback
#: computation, because a tokens/second figure synthesized from two counters and an uptime would be
#: an average over the server's whole life presented as a current rate.
_RATE_METRIC_KEYS: Tuple[str, ...] = ("predicted_tokens_seconds", "decoded_tokens_seconds")

#: The metric naming the fraction of the KV cache in use. Same rule: present or absent, never zero.
_KV_USAGE_KEY: str = "kv_cache_usage_ratio"

#: The ``-00002-of-00005`` shard marker is owned by :mod:`forgeloop.fleet.quant`, which exposes the
#: position/width-aware :func:`~forgeloop.fleet.quant.shard_name` this module needs. It was once
#: re-declared here, one digit-class stricter than the owner: the hub happily grouped a hand-rolled
#: ``model-1-of-3.gguf`` set, and then the private pattern failed to match it, so :func:`_shard_name`
#: returned part 1 for EVERY index and the "download the whole set" path fetched part 1 three times
#: and parts 2 and 3 never. Nothing downstream could see it — the reconstructed files carry explicit
#: shard fields, so the completeness check called the set whole.


# =============================================================================================
# Status
# =============================================================================================
@dataclass
class SessionStatus:
    """A point-in-time reading of a running session. Every unknown is ``None``, never 0.

    The ``*_basis`` fields are the reason this is a record and not a formatted string: a caller
    that charts ``decode_tps`` must be able to tell a measured 41 tok/s from a predicted one, and
    the fleet's rule is that provenance lives in the data model rather than in a footnote."""

    model: str = ""
    runtime: str = ""
    base_url: str = ""
    openai_base_url: str = ""
    alive: bool = False
    healthy: bool = False
    uptime_s: Optional[float] = None
    load_time_s: Optional[float] = None

    decode_tps: Optional[float] = None
    #: ``"measured"``, ``"estimated"`` or ``"unknown"``.
    decode_basis: str = "unknown"

    context_total: int = 0
    context_used: Optional[int] = None

    vram_bytes: Optional[int] = None
    ram_bytes: Optional[int] = None
    #: Where the memory numbers came from (``"nvidia-smi"``, ``"psutil"``, ``""`` ...).
    memory_source: str = ""

    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        from forgeloop.fleet.types import dc_to_dict

        return dc_to_dict(self)

    def format(self) -> str:
        """One block for the CLI. Unknowns print as ``?``; estimates are labelled as estimates."""
        used = "?" if self.context_used is None else f"{self.context_used:,}"
        rate = "?" if self.decode_tps is None else fmt_tps(self.decode_tps)
        label = {"measured": "measured", "estimated": "estimated, not measured"}.get(
            self.decode_basis, "unknown"
        )
        lines = [
            f"  model        {self.model or '?'}  ({self.runtime or '?'})",
            f"  endpoint     {self.openai_base_url or '?'}",
            f"  state        {'serving' if self.healthy else ('running' if self.alive else 'stopped')}"
            + (f", up {human_duration(self.uptime_s)}" if self.uptime_s else ""),
            f"  speed        {rate} ({label})",
            f"  context      {used} of {self.context_total:,} tokens in use",
            f"  memory       VRAM {fmt_bytes(self.vram_bytes)}   RAM {fmt_bytes(self.ram_bytes)}"
            + (f"   (via {self.memory_source})" if self.memory_source else ""),
        ]
        if self.load_time_s is not None:
            lines.append(f"  loaded in    {human_duration(self.load_time_s)} (measured)")
        lines += [f"  note         {n}" for n in self.notes]
        return "\n".join(lines)


# =============================================================================================
# Session
# =============================================================================================
@dataclass
class Session:
    """A running local model, plus everything that had to happen to get it running.

    Construct via :func:`start`, never directly: the constructor takes an already-launched handle,
    and building one by hand skips the presence checks and the recovery ladder that make a launch
    reliable.

    Use as a context manager. :meth:`stop` is idempotent and never raises, so a ``with`` block
    cleans up even while another exception is propagating — which is the case that matters, since
    the exception a user needs to see must not be replaced by a secondary one about a process that
    was already gone."""

    plan: Plan
    adapter: Any
    handle: RuntimeHandle
    #: The configuration that ACTUALLY launched — not necessarily ``plan.config``, because the
    #: recovery ladder may have shrunk it and the autotuner may have replaced it.
    config: InferenceConfig
    #: One :func:`forgeloop.fleet.recovery.format_recovery` block per successful recovery, in
    #: order. Empty when the first launch worked. This is user-facing text, meant to be printed.
    recovery_log: List[str] = field(default_factory=list)
    #: Measurements taken during this session, in the order they were taken.
    benchmarks: List[BenchmarkResult] = field(default_factory=list)
    #: The autotuner's own log, when tuning ran.
    tuning: Optional[autotune_mod.TuningReport] = None
    #: How many launch attempts it took (1 = it worked first time).
    attempts: int = 1
    notes: List[str] = field(default_factory=list)
    _stopped: bool = False

    # -- endpoints ----------------------------------------------------------------------------
    @property
    def base_url(self) -> str:
        """The server's ROOT url — ``/health``, ``/metrics`` and llama.cpp's native routes."""
        return self.handle.base_url

    @property
    def openai_base_url(self) -> str:
        """The OpenAI-compatible base, ``.../v1`` — what a ForgeLoop provider config must use.

        :mod:`forgeloop.providers.openai_compatible` appends ``/chat/completions`` to whatever it
        is given, so this value and that provider compose into the right URL and the root
        :attr:`base_url` would not. Pass this one into ``configs/models.fleet.yaml``."""
        return self.handle.openai_base_url

    @property
    def pid(self) -> int:
        return self.handle.pid

    @property
    def model_name(self) -> str:
        return self.plan.display_name or Path(self.config.model_path).name

    @property
    def measured(self) -> Optional[BenchmarkResult]:
        """The best measurement taken in this session, or ``None`` if nothing was measured."""
        usable = [b for b in self.benchmarks if b.ok and b.sane and b.decode_tps > 0]
        if not usable:
            return None
        try:
            return bench_mod.compare(usable)
        except FleetError:  # unreachable given the filter; compare owns the rule
            return None

    # -- lifecycle ----------------------------------------------------------------------------
    def stop(self) -> None:
        """Stop the server. Idempotent, safe on an already-dead process, never raises."""
        if self._stopped:
            return
        self._stopped = True
        try:
            self.adapter.stop(self.handle)
        except Exception:  # noqa: BLE001 - stop() runs in finally blocks; it must not throw
            pass

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop()
        return False

    def healthy(self) -> bool:
        """Is the server answering right now? Cheap, never raises."""
        try:
            return bool(self.adapter.health(self.handle))
        except Exception:  # noqa: BLE001
            return False

    # -- observation --------------------------------------------------------------------------
    def status(self, *, memory_sampler: Optional[Callable[[Optional[int]], Any]] = None) -> SessionStatus:
        """What this session is doing right now. Never raises; unknowns stay unknown.

        Four sources, each independently optional: the handle (uptime, measured load time), the
        adapter's ``metrics()`` (the server's own counters — context occupancy, and a decode rate
        on builds that export one), this session's benchmarks (a measured rate, if anything
        measured), and an OS memory sample. Anything unavailable leaves its field ``None`` and,
        where it is worth saying out loud, adds a note.

        ``memory_sampler`` is injected by the tests so a status call spawns no ``nvidia-smi``."""
        st = SessionStatus(
            model=self.model_name,
            runtime=self.config.runtime or self.plan.runtime.name,
            base_url=self.base_url,
            openai_base_url=self.openai_base_url,
            alive=self.handle.alive,
            healthy=self.healthy(),
            load_time_s=self.handle.load_time_s,
            context_total=int(self.config.context),
            notes=list(self.notes),
        )

        metrics = self._metrics()
        # Uptime comes from the ADAPTER, not from arithmetic here: `handle.started_at` is a
        # monotonic stamp whose epoch is meaningless outside the process that took it, and the
        # adapter is the thing that knows both ends of that clock.
        up = metrics.get("uptime_s")
        st.uptime_s = float(up) if isinstance(up, (int, float)) else None

        ratio = metrics.get(_KV_USAGE_KEY)
        if isinstance(ratio, (int, float)) and ratio == ratio:
            st.context_used = int(max(0.0, min(1.0, float(ratio))) * st.context_total)

        best = self.measured
        if best is not None:
            st.decode_tps, st.decode_basis = float(best.decode_tps), "measured"
        else:
            live = _rate_from_metrics(metrics)
            if live is not None:
                st.decode_tps, st.decode_basis = live, "measured"
            elif self.plan.prediction.decode_tps > 0:
                st.decode_tps = float(self.plan.prediction.decode_tps)
                st.decode_basis = "estimated"
                st.notes.append(
                    "the speed above is ForgeLoop's estimate — run `forgeloop fleet optimize` to "
                    "measure it"
                )

        sample = self._memory_sample(memory_sampler)
        if sample is not None:
            st.ram_bytes = sample.ram_bytes
            st.vram_bytes = sample.vram_bytes
            st.memory_source = sample.source
        return st

    def describe(self, *, memory_sampler: Optional[Callable[[Optional[int]], Any]] = None) -> str:
        """A block naming the endpoint, the recovery history and how to wire it into ForgeLoop.

        ``memory_sampler`` is passed straight through to :meth:`status`; it exists so a caller
        that already has a reading (or a test that wants none) does not pay for a second one."""
        out = [f"ForgeLoop fleet: {self.model_name} is serving at {self.openai_base_url}"]
        if self.attempts > 1:
            out.append(
                f"  it took {self.attempts} attempts; what changed is below"
            )
        out.append("")
        out.append(self.status(memory_sampler=memory_sampler).format())
        if self.recovery_log:
            out += ["", "-- recovery --------------------------------------------------------"]
            out += self.recovery_log
        if self.tuning is not None:
            out += ["", autotune_mod.format_report(self.tuning)]
        out += [
            "",
            "To use it from a ForgeLoop agent role, in configs/models.fleet.yaml:",
            "  provider: fleet",
            f"  base_url: {self.openai_base_url}",
        ]
        return "\n".join(out)

    # -- internals ----------------------------------------------------------------------------
    def _metrics(self) -> Dict[str, Any]:
        try:
            got = self.adapter.metrics(self.handle)
        except Exception:  # noqa: BLE001 - metrics are a bonus
            return {}
        return dict(got) if isinstance(got, dict) else {}

    def _memory_sample(self, sampler: Optional[Callable[[Optional[int]], Any]]) -> Any:
        fn = sampler if sampler is not None else bench_mod.sample_memory
        try:
            return fn(self.handle.pid or None)
        except Exception:  # noqa: BLE001
            return None


def _rate_from_metrics(metrics: Dict[str, Any]) -> Optional[float]:
    """A decode rate from the server's own counters, or ``None``. A lookup, never a derivation."""
    for key in _RATE_METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, (int, float)) and value == value and value > 0:
            return float(value)
    return None


# =============================================================================================
# start()
# =============================================================================================
def start(
    plan_or_reference: Union[Plan, str],
    *,
    hardware: Optional[Any] = None,
    pref: Optional[UserPreference] = None,
    hub: Optional[Any] = None,
    runtime: Optional[Any] = None,
    adapter: Optional[Any] = None,
    offline: bool = False,
    allow_download: bool = True,
    autotune_budget_s: float = 0.0,
    benchmarker: Optional[autotune_mod.Benchmarker] = None,
    store: autotune_mod.StoreLike = None,
    max_launch_attempts: int = DEFAULT_MAX_LAUNCH_ATTEMPTS,
    launcher: Optional[Callable[[InferenceConfig], RuntimeHandle]] = None,
    downloader: Optional[Callable[[Sequence[ModelFile], Path], List[Path]]] = None,
    progress: Optional[Any] = None,
    clock: Callable[[], float] = time.monotonic,
) -> Session:
    """Plan if needed, make the model present, launch it, and return a live :class:`Session`.

    ``plan_or_reference`` is either a :class:`~forgeloop.fleet.plan.Plan` you already have (the
    CLI's ``forgeloop fleet plan`` output, so the user can see the plan before agreeing to it) or a
    reference string, in which case :func:`forgeloop.fleet.plan.plan` runs with the arguments given
    here. A plan that failed raises immediately with its own error and next step — a session must
    never launch a configuration the planner rejected.

    ``autotune_budget_s > 0`` (with a ``benchmarker``) measures the top candidates and their
    neighbourhood before settling. The sequence is deliberate: ForgeLoop launches the planned
    configuration FIRST, so a user who Ctrl-Cs during tuning still had a working endpoint, then
    stops it, tunes, and relaunches the winner. Tuning costs the budget plus one extra model load,
    and it is what converts ``status().decode_basis`` from ``"estimated"`` to ``"measured"``.

    ``launcher`` and ``downloader`` are injection seams; with both supplied this function spawns no
    process and opens no socket, which is how ``tests/test_fleet_session.py`` covers the recovery
    path without a GPU.

    Raises :class:`~forgeloop.fleet.types.FleetError` (or its subclass
    :class:`~forgeloop.fleet.runtimes.base.LaunchError`) when there is nothing to run and no rung
    left to try. Unlike :func:`forgeloop.fleet.plan.plan`, this one DOES raise: the caller asked
    for a running server, and returning an object that is not one would be the worse contract."""
    the_plan = _resolve_plan(plan_or_reference, hardware=hardware, pref=pref, hub=hub,
                            runtime=runtime, offline=offline)
    if not the_plan.ok or the_plan.config is None:
        raise FleetError(
            f"{the_plan.error or 'the planner produced no configuration'}"
            + (f" — {the_plan.next_step}" if the_plan.next_step else "")
        )

    adapter_obj = _resolve_adapter(adapter, the_plan)
    launch = launcher if launcher is not None else adapter_obj.launch

    config = ensure_model(
        the_plan.config,
        the_plan,
        # Either source of the flag forbids the network. A plan made online can still be STARTED
        # offline (the CLI's `--offline` on a cached plan), and a plan made offline never becomes
        # online just because `start()` was called without the flag.
        offline=bool(offline) or the_plan.offline,
        allow_download=allow_download,
        downloader=downloader,
        progress=progress,
        hub=hub,
    )

    handle, attempts, recovery_log = _launch_with_recovery(
        launch, config, the_plan, max_attempts=max_launch_attempts
    )
    session = Session(plan=the_plan, adapter=adapter_obj, handle=handle, config=handle.config,
                      recovery_log=recovery_log, attempts=attempts)
    for note in handle.dropped:
        session.notes.append(f"this build does not support {note}; ForgeLoop left it out")

    if autotune_budget_s > 0 and benchmarker is not None:
        _tune_in_place(session, launch, the_plan, budget_s=autotune_budget_s,
                       benchmarker=benchmarker, store=store,
                       max_launch_attempts=max_launch_attempts, clock=clock)
    return session


def _resolve_plan(
    plan_or_reference: Union[Plan, str],
    *,
    hardware: Optional[Any],
    pref: Optional[UserPreference],
    hub: Optional[Any],
    runtime: Optional[Any],
    offline: bool,
) -> Plan:
    if isinstance(plan_or_reference, Plan):
        return plan_or_reference
    return plan_mod.plan(str(plan_or_reference), hardware=hardware, pref=pref, hub=hub,
                         runtime=runtime, offline=offline)


def _resolve_adapter(adapter: Optional[Any], the_plan: Plan) -> Any:
    """The runtime adapter to drive: the injected one, or the registered one for this plan."""
    if adapter is not None and not isinstance(adapter, str):
        return adapter
    from forgeloop.fleet.runtimes import base as runtimes_base

    name = adapter if isinstance(adapter, str) and adapter else (
        the_plan.config.runtime if the_plan.config else ""
    ) or the_plan.runtime.name or plan_mod.DEFAULT_RUNTIME
    return runtimes_base.get_adapter(name)


# =============================================================================================
# Presence — the model file must exist before anything is launched
# =============================================================================================
def ensure_model(
    config: InferenceConfig,
    the_plan: Plan,
    *,
    offline: bool = False,
    allow_download: bool = True,
    downloader: Optional[Callable[[Sequence[ModelFile], Path], List[Path]]] = None,
    progress: Optional[Any] = None,
    hub: Optional[Any] = None,
) -> InferenceConfig:
    """Return ``config`` with ``model_path`` pointing at a file that exists on this machine.

    The search order, cheapest and least surprising first:

    1. **The path as given**, when it is already an absolute path that exists — which is always
       the case for a local reference, because :func:`forgeloop.fleet.plan.plan` puts the real
       path in the config.
    2. **The Hugging Face cache**, via :func:`forgeloop.fleet.cache.find_in_hf_cache`. This is the
       step that stops ForgeLoop re-downloading what ``huggingface-cli`` already fetched. It
       returns the SNAPSHOT path, not the blob, because llama.cpp finds the other shards of a
       sharded model by name in the same directory.
    3. **The fleet's own model directory**, for anything ForgeLoop downloaded itself.
    4. **Download**, and only here: never offline, never without ``allow_download``, and always
       the WHOLE shard set (a model missing part 3 of 5 is not a model).

    Raises :class:`~forgeloop.fleet.types.FleetError` with a next step, rather than launching a
    server against a path that is not there and letting it fail thirty seconds later."""
    raw = str(config.model_path or "")
    if not raw:
        raise FleetError("the plan produced no model path to launch")

    direct = Path(raw)
    if direct.is_file():
        return config

    ref = the_plan.ref
    repo_id = (ref.repo_id if ref is not None else "") or the_plan.model.repo_id
    if not repo_id:
        raise FleetError(
            f"{raw} does not exist and ForgeLoop does not know which repository it came from"
        )

    found = _find_local(repo_id, raw)
    if found is not None:
        return replace(config, model_path=str(found))

    wanted = _files_for(the_plan, raw)
    if offline or not allow_download:
        why = "ForgeLoop is in offline mode" if offline else "downloading is disabled"
        size = sum(int(f.size_bytes) for f in wanted)
        raise FleetError(
            f"{raw} is not on this machine and {why} — it would need "
            f"{fmt_bytes(size) if size else 'a download'} from {repo_id}"
        )

    dest = cache_mod.models_dir() / cache_mod.hf_repo_dirname(repo_id)
    dest.mkdir(parents=True, exist_ok=True)
    paths = _download(wanted, dest, the_plan, downloader=downloader, progress=progress, hub=hub)
    if not paths:
        raise FleetError(f"nothing was downloaded for {raw}")
    return replace(config, model_path=str(paths[0]))


def _find_local(repo_id: str, filename: str) -> Optional[Path]:
    """The file in either local cache, or ``None``. Never touches the network.

    Delegates to :func:`forgeloop.fleet.cache.find_local_model` so that this — the lookup that
    decides whether a download HAPPENS — and :attr:`forgeloop.fleet.plan.Plan.download_bytes` — the
    number that tells the user whether one will — can never disagree."""
    return cache_mod.find_local_model(repo_id, filename)


def _files_for(the_plan: Plan, filename: str) -> List[ModelFile]:
    """Every file needed to launch ``filename`` — the whole shard set, not just the first part.

    The plan's ``model_files`` are GROUPED entries (one per quantization, pointing at shard 1 with
    the summed size), which is the right shape for planning and the wrong one for downloading. So
    the shard set is reconstructed from the grouped entry's ``shard_total``, using the same
    ``-00002-of-00005`` spelling the hub uses."""
    group = download_mod.shard_group(str(filename or ""))
    for f in the_plan.model_files:
        if download_mod.shard_group(f.filename) != group:
            continue
        total = int(f.shard_total or 0)
        if total <= 1:
            return [f]
        # The grouped entry's size is the SUM over the set, so split it evenly rather than
        # claiming each shard is the whole model. It is only used for the pre-flight disk check,
        # where the sum is what matters and the per-file split does not.
        per = max(1, int(f.size_bytes) // total) if f.size_bytes else 0
        return [
            replace(f, filename=_shard_name(f.filename, i), size_bytes=per,
                    shard_index=i, shard_total=total, sha256=None)
            for i in range(1, total + 1)
        ]
    return [ModelFile(repo_id=the_plan.model.repo_id, filename=filename)]


def _shard_name(first_shard: str, index: int) -> str:
    """Shard ``index`` of the set ``first_shard`` belongs to, preserving the repo's own spelling.

    Thin alias for :func:`forgeloop.fleet.quant.shard_name` — the marker and the width-preserving
    substitution live with :func:`~forgeloop.fleet.quant.parse_shard`, which is what the hub used to
    decide this was a shard set in the first place."""
    return quant_mod.shard_name(first_shard, index)


def refuse_unsafe_files(files: Sequence[ModelFile]) -> None:
    """Raise :class:`FleetError` before anything is fetched if the file set contains code.

    ``forgeloop/fleet/security.py`` was written to answer "does this repo contain anything that
    runs?" and then nothing called it, which made the module's own promise ("the check runs BEFORE
    the download as well as after it") untrue. This is that call site.

    In practice the fleet only ever resolves ``.gguf`` files, so on the happy path this is a no-op
    and it costs a dictionary lookup per filename. That is exactly why it belongs here: the gate is
    cheap while it is redundant, and the day something upstream widens what "the file to launch"
    can be — a safetensors path, a repo-supplied loader script, a mirror that renamed a pickle to
    ``.gguf.bin`` — it is the difference between a refusal and an execution.

    Only ``DANGEROUS`` refuses. ``CAUTION`` (an archive, an unrecognised extension) is reported by
    :func:`forgeloop.fleet.security.explain` at the planning stage and is the user's call; a hard
    stop on it would block legitimate repos and teach people to route around the check."""
    from forgeloop.fleet.security import RiskLevel, scan_repo_files

    report = scan_repo_files(list(files))
    if report.level is not RiskLevel.DANGEROUS:
        return
    names = sorted({f.path for f in report.by_level(RiskLevel.DANGEROUS)})[:5]
    raise FleetError(
        "refusing to download: this file set contains something that executes when it is loaded ("
        + ", ".join(names) + "). ForgeLoop's local fleet serves GGUF weights, which are data; it "
        "does not fetch or run code from a model repository."
    )


def _download(
    files: Sequence[ModelFile],
    dest: Path,
    the_plan: Plan,
    *,
    downloader: Optional[Callable[[Sequence[ModelFile], Path], List[Path]]],
    progress: Optional[Any],
    hub: Optional[Any],
) -> List[Path]:
    refuse_unsafe_files(files)
    if downloader is not None:
        return list(downloader(files, dest))
    revision = the_plan.ref.revision if the_plan.ref is not None else "main"

    def url_for(f: ModelFile) -> str:
        if hub is not None and hasattr(hub, "resolve_url"):
            return hub.resolve_url(f.repo_id or the_plan.model.repo_id, f.filename, revision or "main")
        return download_mod.hf_file_url(f, revision or "main")

    return download_mod.download_all(files, dest, url_for=url_for, progress=progress)


# =============================================================================================
# Launch, with the recovery ladder in the loop
# =============================================================================================
def _launch_with_recovery(
    launch: Callable[[InferenceConfig], RuntimeHandle],
    config: InferenceConfig,
    the_plan: Plan,
    *,
    max_attempts: int,
) -> Tuple[RuntimeHandle, int, List[str]]:
    """Launch, and on failure diagnose-shrink-retry until it works or there is nothing left.

    The loop's three exits, in the order they are checked:

    * **It worked.** Return the handle, the attempt count and the recovery narration.
    * **The failure is terminal.** A missing binary, an architecture this build does not know, a
      corrupt file: no configuration change fixes those, and
      :func:`forgeloop.fleet.recovery.terminal_advice` says so. We raise with
      :func:`forgeloop.fleet.recovery.format_terminal`, which prints the server's own line, what it
      means, and what the user must do — and explicitly does NOT claim ForgeLoop changed anything.
    * **The ladder is out of rungs**, or the attempt budget is spent. Raise with the last error and
      the full narration of what was already tried, so the user is not told "it failed" about six
      attempts they cannot see.

    Every accepted rung is narrated through :func:`forgeloop.fleet.recovery.format_recovery` WITH
    both memory estimates, so the message says "6.1 GB estimated -> 4.3 GB estimated" and labels
    both as estimates. That is the difference between "ForgeLoop shrank something" and an
    explanation."""
    ladder = recovery_mod.RecoveryLadder(model=the_plan.model, hardware=the_plan.hardware)
    ladder.mark_tried(config)
    log: List[str] = []
    attempts = 0
    last: Optional[BaseException] = None

    while attempts < max(1, int(max_attempts)):
        attempts += 1
        try:
            return launch(config), attempts, log
        except LaunchError as exc:
            last = exc
            evidence_text = "\n".join(exc.log_tail) or str(exc)
            diagnosis = recovery_mod.diagnose(evidence_text)
            advice = recovery_mod.terminal_advice(diagnosis.kind)
            if advice:
                raise FleetError(
                    recovery_mod.format_terminal(diagnosis.kind, diagnosis.evidence)
                    + _already_tried(log)
                ) from exc
            step = ladder.next(config, diagnosis.kind)
            if step is None:
                break
            log.append(recovery_mod.format_recovery(
                config, step.config, diagnosis.kind, diagnosis.evidence,
                before_estimate=_estimate_or_none(the_plan, config),
                after_estimate=_estimate_or_none(the_plan, step.config),
                result="retrying with the settings above",
            ))
            config = step.config

    raise FleetError(
        f"ForgeLoop could not start the model after {attempts} attempt(s): {last}"
        + _already_tried(log)
    ) from last


def _already_tried(log: Sequence[str]) -> str:
    if not log:
        return ""
    return "\n\nWhat ForgeLoop already tried:\n" + "\n".join(log)


def _estimate_or_none(the_plan: Plan, config: InferenceConfig) -> Optional[Any]:
    """The memory estimate for ``config``, or ``None`` when it cannot be sized.

    ``None`` is a legitimate answer and is why this wrapper exists: a model profile that came from
    a name has no layer count, :func:`forgeloop.fleet.memory.estimate` refuses to invent one, and
    the recovery message is still worth printing without the before/after byte figures."""
    try:
        return memory_mod.estimate(the_plan.model, config, the_plan.hardware)
    except Exception:  # noqa: BLE001
        return None


# =============================================================================================
# Tuning, in place
# =============================================================================================
def _tune_in_place(
    session: Session,
    launch: Callable[[InferenceConfig], RuntimeHandle],
    the_plan: Plan,
    *,
    budget_s: float,
    benchmarker: autotune_mod.Benchmarker,
    store: autotune_mod.StoreLike,
    max_launch_attempts: int,
    clock: Callable[[], float],
) -> None:
    """Stop the running server, autotune, relaunch the winner. Mutates ``session`` in place.

    The autotuner's ``handle_factory`` is the same recovery-aware launcher used for the first
    start, so a candidate that OOMs during tuning shrinks and retries exactly as the initial launch
    would — and the narration lands in the same :attr:`Session.recovery_log`.

    If tuning produces nothing measurable the session is relaunched with the configuration it
    already had, so the failure mode of a bad tune is "you waited and nothing changed", never "your
    server is gone"."""
    session.stop()
    session._stopped = False  # the session is about to hold a new handle

    report = autotune_mod.TuningReport()

    # The path the first launch actually used. The autotuner derives its candidates from `the_plan`,
    # whose `chosen.config.model_path` is still the bare Hugging Face FILENAME — `ensure_model` runs
    # on the way into the first launch and its result never travels back into the plan. So every
    # tuning candidate arrived carrying "Qwen3-4B-Q4_K_M.gguf" and llama-server answered "model file
    # does not exist", on a machine where the file was sitting in the fleet's own cache. Observed on
    # this box: `fleet optimize` failed both attempts while `fleet cache --list` listed the model.
    # Re-pointing here rather than rewriting the plan keeps ONE owner of "where does this model
    # live" (ensure_model) and makes the tuner correct by construction: it varies gpu_layers,
    # threads and batch, never the model file, so the resolved path is invariant across candidates.
    resolved_path = str(session.config.model_path or "")

    def repoint(config: InferenceConfig) -> InferenceConfig:
        """The plan's bare filename -> the file that is really on this disk. Pure, idempotent.

        Handed to the autotuner as its `resolve_config` so the rewrite happens ONCE, before the
        configuration is evaluated, logged and — the part that used to be broken — persisted. The
        first version of this fix rewrote the path inside the launch factory only, which started the
        right file but recorded the wrong one: the winner written to the ConfigStore carried a bare
        filename, so `fleet bench` could find the saved entry and then fail to launch it with "model
        file does not exist"."""
        if resolved_path and str(config.model_path or "") != resolved_path:
            return replace(config, model_path=resolved_path)
        return config

    def factory(config: InferenceConfig) -> RuntimeHandle:
        handle, _, log = _launch_with_recovery(launch, repoint(config), the_plan,
                                               max_attempts=max_launch_attempts)
        session.recovery_log.extend(log)
        return handle

    def stopper(handle: Any) -> None:
        try:
            session.adapter.stop(handle)
        except Exception:  # noqa: BLE001
            pass

    winner, results = autotune_mod.autotune(
        factory, the_plan, budget_s=budget_s, benchmarker=benchmarker, store=store,
        stopper=stopper, resolve_config=repoint, clock=clock, report=report,
    )
    session.benchmarks.extend(results)
    session.tuning = report

    # Belt and braces on the last step: `autotune` resolves every config it evaluates, but its
    # fallback winner when nothing could be measured is the plan's own configuration, and a tuned
    # winner that cannot be relaunched would undo the whole measurement at the last step.
    winner = repoint(winner)

    handle, attempts, log = _launch_with_recovery(launch, winner, the_plan,
                                                  max_attempts=max_launch_attempts)
    session.handle = handle
    session.config = handle.config
    session.attempts += attempts
    session.recovery_log.extend(log)
