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

4. **The front door, when one is asked for.** ``start(..., gateway=True)`` puts
   :class:`forgeloop.fleet.gateway.Gateway` in front of the runtime: one authenticated endpoint that
   speaks both the OpenAI shape (``/v1/chat/completions``) and the Anthropic shape
   (``/v1/messages``), so an editor plugin, an agent framework or anything built on either SDK can
   be pointed at a local model with the two things it already knows how to take — a base URL and an
   API key. Three orderings in this module make that safe rather than merely working, and each of
   them is a failure this package has to be able to survive:

   * **The gateway starts LAST**, after the upstream is healthy and after any tuning. The gateway's
     upstream is fixed at construction (that is what stops it being an open forward proxy), and
     tuning *relaunches* the server on a possibly different port — so a gateway started before the
     tuner would end up pointing at a dead one.
   * **A gateway that cannot bind stops the upstream** before it raises. A failure that leaves an
     orphaned llama-server holding several gigabytes of VRAM costs the user their GPU until they
     find the process, which is a far worse outcome than the port conflict that caused it.
   * **:meth:`Session.stop` tears the gateway down BEFORE the runtime**, in a ``finally``, so no
     thread and no listening socket outlives the model it was fronting — and the runtime is stopped
     even if the gateway's own shutdown misbehaves.

   Defence in depth goes with it: when the gateway is enabled ForgeLoop mints a **separate**
   internal key, writes it 0600 to a ``--api-key-file`` (never ``--api-key`` — a command line is
   readable by every other process on the machine), and llama-server then refuses anything that does
   not carry it. That protects the upstream **even if the gateway is bypassed** — another process on
   this machine can dial the loopback port directly, and without the file it would be served. It is
   a *second* lock, not the primary one: llama-server reads that file once at startup, so revocation
   is immediate at the gateway and only takes effect here on a restart.

5. **Status that distinguishes measured from estimated.** :meth:`Session.status` reports a decode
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
* The gateway is **off by default**, and with it off nothing here has changed: one unauthenticated
  server on ``127.0.0.1``, exactly as before. That is not a security posture, it is the status quo,
  and it is only defensible because the port is loopback.
* ``stop()`` removes the ``--api-key-file`` on the way out, but ``unlink`` deletes a directory
  entry, not the bytes on the medium. The mitigation that does not depend on the filesystem is that
  the key in it is one ForgeLoop minted for that session and nothing else accepts it afterwards.
* A session that is never stopped (a killed process, a crashed interpreter) leaves that file behind.
  It is 0600 inside a 0700 directory under the fleet cache, it names no path but its own, and the
  key it holds died with the server — but it is litter, and ``forgeloop fleet`` should sweep
  ``<cache>/run`` on a later start.

PURE STDLIB.
"""
from __future__ import annotations

import hmac
import inspect
import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet import autotune as autotune_mod
from forgeloop.fleet import bench as bench_mod
from forgeloop.fleet import cache as cache_mod
from forgeloop.fleet import download as download_mod
from forgeloop.fleet import keys as keys_mod
from forgeloop.fleet import memory as memory_mod
from forgeloop.fleet import plan as plan_mod
from forgeloop.fleet import quant as quant_mod
from forgeloop.fleet import recovery as recovery_mod
from forgeloop.fleet import residency as residency_mod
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

LOG = logging.getLogger("forgeloop.fleet.session")

__all__ = [
    "DEFAULT_GATEWAY_HOST",
    "DEFAULT_MAX_LAUNCH_ATTEMPTS",
    "MIN_SUPPLIED_KEY_CHARS",
    "EphemeralKeyStore",
    "Session",
    "SessionStatus",
    "ensure_model",
    "recheck_residency",
    "refresh_memory",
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

#: The only address a session will bind a gateway to unless told otherwise, in words rather than by
#: omission: **this machine and nothing else**. Anything routable needs ``allow_remote=True`` AND at
#: least one key, and :func:`start` says so before it refuses.
DEFAULT_GATEWAY_HOST: str = "127.0.0.1"

#: Floor on the length of a **caller-supplied** plaintext key, in characters. A **documented prior,
#: not a measurement**: it is roughly the point below which a key is a password, and a password on
#: an endpoint that answers as fast as a local model is guessable at leisure by anything that can
#: reach the port. ForgeLoop's own keys (:func:`forgeloop.fleet.keys.generate`) are 46 characters
#: carrying 256 bits, so this floor never fires on them; it exists for the caller who passes a
#: string they typed. It is a floor on *length*, which is all a receiving function can check — it
#: cannot tell ``correcthorsebattery`` from 19 random characters, and does not pretend to.
MIN_SUPPLIED_KEY_CHARS: int = 16

#: The label on the internal key ForgeLoop mints for the upstream. It never reaches a keystore file
#: (it is not issued to anybody), so this is only ever seen in a note or a log line.
UPSTREAM_KEY_NAME: str = "forgeloop fleet upstream lock (this session only)"

#: The ``-00002-of-00005`` shard marker is owned by :mod:`forgeloop.fleet.quant`, which exposes the
#: position/width-aware :func:`~forgeloop.fleet.quant.shard_name` this module needs. It was once
#: re-declared here, one digit-class stricter than the owner: the hub happily grouped a hand-rolled
#: ``model-1-of-3.gguf`` set, and then the private pattern failed to match it, so :func:`_shard_name`
#: returned part 1 for EVERY index and the "download the whole set" path fetched part 1 three times
#: and parts 2 and 3 never. Nothing downstream could see it — the reconstructed files carry explicit
#: shard fields, so the completeness check called the set whole.


# =============================================================================================
# Keys held for the life of one session
# =============================================================================================
def _printable_key_id(identifier: str) -> bool:
    """May this key id be shown? A backstop against a keystore that used the key as its own id.

    Not a normal path: both stores in this package derive an id by hashing the digest, so nothing
    here can produce a key-shaped one. It exists because a key id reaches a terminal, a log line and
    ``--json``, and a credential in one of those is a credential in all three — and
    :meth:`Session.key_ids` accepts *any* object with a keystore's shape, including one somebody
    else wrote. :func:`forgeloop.fleet.keys.looks_like_api_key` owns the pattern, so this cannot
    drift from the scanner that finds a leaked key elsewhere.

    Empty ids are dropped too: an id nobody can revoke with is noise in a table."""
    if not identifier:
        return False
    if keys_mod.looks_like_api_key(identifier):
        LOG.warning("session: a keystore returned a key-shaped id; it was not printed. A key id "
                    "must not be derived from the key itself")
        return False
    return True


def _clean_supplied_key(value: Any, index: int) -> str:
    """Validate one caller-supplied plaintext key. Returns it; raises without ever echoing it.

    Three refusals, in the order a mistake is likely to be made: something that is not a string (a
    caller passed an :class:`~forgeloop.fleet.keys.ApiKey` record, which holds only a digest and
    cannot produce a key), something empty or whitespace, and something shorter than
    :data:`MIN_SUPPLIED_KEY_CHARS`. Control characters are refused too — they would survive into a
    ``--api-key-file`` line and forge or truncate an entry there.

    **No message here contains the value.** An exception string ends up in a log, a traceback, a bug
    report and an LLM transcript, and :mod:`forgeloop.fleet.keys` makes the same promise about the
    same class of function; a length and a position say everything the caller needs."""
    if isinstance(value, keys_mod.ApiKey):
        raise FleetError(
            f"api_keys[{index}] is an ApiKey record, not a key. The keystore holds only a hash and "
            "cannot recover the plaintext — pass the string KeyStore.create() returned, or pass the "
            "KeyStore itself as api_keys= and let the gateway verify against it")
    if not isinstance(value, str):
        raise FleetError(
            f"api_keys[{index}] is a {type(value).__name__}; each key must be the plaintext string")
    text = value.strip()
    if not text:
        raise FleetError(f"api_keys[{index}] is empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise FleetError(
            f"api_keys[{index}] contains a control character; a newline in a key forges a second "
            "entry in llama.cpp's --api-key-file and a tab or return silently changes the key")
    if len(text) < MIN_SUPPLIED_KEY_CHARS:
        raise FleetError(
            f"api_keys[{index}] is {len(text)} characters; ForgeLoop will not put a key shorter "
            f"than {MIN_SUPPLIED_KEY_CHARS} in front of a model server, because anything that can "
            f"reach the port can guess it. `forgeloop fleet keys create` mints a real one")
    return text


class EphemeralKeyStore:
    """The keys one session accepts, held as digests, for as long as the process lives.

    This is the small sibling of :class:`forgeloop.fleet.keys.KeyStore`, and the difference is
    exactly one thing: **there is no file**. It exists for the caller who wants a running,
    authenticated endpoint for the life of a script or a test without touching the user's keystore —
    ``start(gateway=True, api_keys=["fl-..."])``. Anything that needs keys to *survive* the process,
    or to be revoked while it runs, wants the real ``KeyStore``: pass one as ``api_keys`` and it is
    used directly.

    What it keeps from the real store, because the alternative is a test double that models the
    insecure version of a contract and then gets copied:

    * **Only digests.** The plaintexts are hashed in ``__init__`` and the strings are not retained
      on the instance. A repr, a traceback or a ``vars()`` of this object yields nothing usable.
    * **:func:`hmac.compare_digest`, exactly once per record, with no early exit.** Same shape as
      :meth:`forgeloop.fleet.keys.KeyStore.verify` and for the same reason: the number of
      comparisons must not depend on which key was presented.
    * **Fail closed.** An empty key list is a construction error, never a store that accepts
      everything.

    **Honest limits.** Revocation means stopping the session — there is nothing to write a
    ``revoked_at`` to. There is no ``record_usage``, so the gateway's per-key counters live only in
    its own memory (it checks for the method and skips it when absent). And an id here is derived
    the same way the real store derives one (:func:`forgeloop.fleet.keys.key_id_for`), so the same
    key has the same id in both — which is what makes ``fleet keys list`` and a session's status
    line talk about the same thing."""

    def __init__(self, plaintexts: Sequence[str], *, now: Optional[float] = None,
                 label: str = "session key") -> None:
        moment = time.time() if now is None else float(now)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))
        records: List[keys_mod.ApiKey] = []
        seen: set = set()
        for index, item in enumerate(plaintexts):
            digest = keys_mod.key_digest(_clean_supplied_key(item, index))
            if digest in seen:
                continue
            seen.add(digest)
            records.append(keys_mod.ApiKey(
                id=keys_mod.key_id_for(digest),
                name=f"{label} {len(records) + 1}",
                key_hash=digest,
                created_at=stamp,
            ))
        if not records:
            raise FleetError(
                "an authenticated gateway needs at least one key; ForgeLoop will not start one that "
                "accepts every request while claiming to require a key")
        self._records: Tuple[keys_mod.ApiKey, ...] = tuple(records)

    def __repr__(self) -> str:
        return f"EphemeralKeyStore({len(self._records)} key(s): {', '.join(self.key_ids())})"

    def verify(self, presented: Any) -> Optional[keys_mod.ApiKey]:
        """The record for a presented string, or ``None``. Hashes first, compares every record.

        The loop has no ``break`` and no ``return``, and the ``&`` is not an ``and``: a bitwise
        operation on two bools does not short-circuit, so an early match does not change the work
        done on the records after it. See :meth:`forgeloop.fleet.keys.KeyStore.verify` for the full
        argument, including what this does *not* claim to be (constant time in CPython, which no
        Python function is)."""
        digest = keys_mod.key_digest(presented)
        matched: Optional[keys_mod.ApiKey] = None
        for record in self._records:
            hit = hmac.compare_digest(record.key_hash, digest)
            matched = record if (hit & (matched is None)) else matched
        return matched

    def list(self, *, include_revoked: bool = True) -> List[keys_mod.ApiKey]:
        """Every record. Nothing here can be revoked, so ``include_revoked`` changes nothing.

        The keyword exists because :meth:`forgeloop.fleet.gateway.Gateway.keystore_key_count` calls
        a lister with it, and a store that raised ``TypeError`` there would be counted as "could not
        tell" — which the gateway correctly treats as a refusal to bind anywhere routable."""
        return list(self._records)

    def active_count(self) -> int:
        """How many usable keys this store holds. The answer the remote-bind gate asks for."""
        return len(self._records)

    def key_ids(self) -> List[str]:
        """The public ids, in order. Safe to print, to log and to put in ``--json``."""
        return [r.id for r in self._records]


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

    #: The gateway's root URL, or ``""`` when there is no gateway. Everything below is about the
    #: front door, and every one of these fields is inert on the default (no-gateway) path, so a
    #: caller that predates them reads exactly what it read before.
    gateway_base_url: str = ""
    #: What an Anthropic-SDK client should be pointed at, or ``""``. Empty is the honest answer
    #: without a gateway: llama-server does not serve ``/v1/messages`` at all.
    anthropic_base_url: str = ""
    #: Whether the endpoint above demands an API key.
    auth_required: bool = False
    #: The PUBLIC ids of the keys that work right now — never a key, never a digest. Read live from
    #: the keystore at status time, so a key revoked a second ago is already absent here.
    key_ids: List[str] = field(default_factory=list)
    #: Whether llama-server itself was started with ``--api-key-file``. The second lock; see the
    #: module docstring for why it is second and what it still buys.
    upstream_locked: bool = False

    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        from forgeloop.fleet.types import dc_to_dict

        return dc_to_dict(self)

    def format(self) -> str:
        """One block for the CLI. Unknowns print as ``?``; estimates are labelled as estimates.

        The gateway and auth lines appear **only when there is a gateway**. That is not tidiness:
        without one the output is byte-for-byte what it has always been, so nothing that parses or
        diffs this block breaks on a release that merely made a front door possible."""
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
        if self.gateway_base_url:
            # `endpoint` above is already the gateway's /v1 — repeating it here would be noise. What
            # these three lines add is what it cannot show: the other SDK's URL, who may use it, and
            # what is behind it.
            lines.append(f"  anthropic    {self.anthropic_base_url or self.gateway_base_url}"
                         f"   (Anthropic SDKs; the endpoint above is the OpenAI one)")
            if self.auth_required:
                which = ", ".join(self.key_ids) if self.key_ids else "none active"
                lines.append(f"  auth         API key required — active key ids: {which}")
            else:
                lines.append("  auth         NONE — anything on this machine can use this endpoint")
            lines.append(
                f"  upstream     {self.base_url or '?'}   " + (
                    "(locked: llama-server has its own --api-key-file)" if self.upstream_locked else
                    "(NOT locked: anything on this machine can reach the model server directly)")
            )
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
    #: The running :class:`forgeloop.fleet.gateway.Gateway`, or ``None`` when this session serves the
    #: runtime directly (the default, and what every caller before Batch 14 gets). Assigned only
    #: after the gateway has actually bound a port — a gateway that failed to start is never stored,
    #: because a half-live object here would make every URL property below a lie.
    gateway: Optional[Any] = None
    #: Path of the 0600 ``--api-key-file`` handed to llama-server, or ``None``. Removed by
    #: :meth:`stop`; the attribute keeps its value afterwards as the record of what was written.
    api_key_file: Optional[Path] = None
    _stopped: bool = False

    # -- endpoints ----------------------------------------------------------------------------
    @property
    def base_url(self) -> str:
        """The MODEL SERVER's root url — ``/health``, ``/metrics`` and llama.cpp's native routes.

        Always the runtime's own address, gateway or not, because those routes are the runtime's and
        the gateway does not carry them. When a gateway is running this port sits behind it and is
        not what a client should be pointed at: :attr:`openai_base_url` is."""
        return self.handle.base_url

    @property
    def upstream_openai_base_url(self) -> str:
        """The runtime's own ``.../v1``, ignoring the gateway. For the fleet's internal callers.

        The benchmarker and the autotuner talk to the model server directly — they are inside the
        trust boundary and measuring the gateway's overhead would be measuring the wrong thing."""
        return self.handle.openai_base_url

    @property
    def openai_base_url(self) -> str:
        """The OpenAI-compatible base, ``.../v1`` — **the URL a client should be given**.

        :mod:`forgeloop.providers.openai_compatible` appends ``/chat/completions`` to whatever it
        is given, so this value and that provider compose into the right URL and the root
        :attr:`base_url` would not. Pass this one into ``configs/models.fleet.yaml``.

        With a gateway running this is the GATEWAY's ``/v1``, which is the whole point of starting
        one: it is the address that is authenticated, that speaks both SDK shapes, and that keeps
        working when the runtime behind it is relaunched. Without one it is the runtime's own — the
        unchanged, pre-Batch-14 answer."""
        if self.gateway is not None:
            return str(self.gateway.openai_base_url)
        return self.handle.openai_base_url

    @property
    def api_base_url(self) -> str:
        """Alias of :attr:`openai_base_url`, spelled the way callers ask for it.

        "Which base URL do I paste into this tool?" is the question; most tools call the answer an
        API base. One name resolving to one property beats two properties that could drift."""
        return self.openai_base_url

    @property
    def anthropic_base_url(self) -> str:
        """What an Anthropic-SDK client should be pointed at, or ``""`` when there is no gateway.

        The SDK appends ``/v1/messages`` itself, so this is a ROOT while
        :attr:`openai_base_url` ends in ``/v1``. The asymmetry belongs to the two SDKs, not to us.

        Empty without a gateway, and empty is the truthful answer rather than an unhelpful one:
        llama-server has no ``/v1/messages`` route at all, so any URL returned here would produce a
        404 that reads like a dead server. The Anthropic shape exists *because* the gateway
        translates it."""
        if self.gateway is None:
            return ""
        return str(self.gateway.anthropic_base_url)

    @property
    def auth_required(self) -> bool:
        """Does the endpoint clients use demand an API key right now?"""
        return bool(self.gateway is not None and getattr(self.gateway, "require_auth", False))

    def key_ids(self) -> List[str]:
        """Public ids of the keys that work right now — **never a key and never a digest**.

        Read from the keystore on every call rather than cached at start, so a key revoked from
        another terminal thirty seconds ago is already gone from this list, exactly as it is already
        gone from what the gateway will accept. An id authenticates nothing: it is a hash of a hash
        (:func:`forgeloop.fleet.keys.key_id_for`) and is safe in a log, a table or ``--json``.

        Returns ``[]`` when there is no gateway, no keystore, or a keystore that will not enumerate
        itself — the last of which is a legitimate answer and must not be reported as "no keys"
        anywhere it would be mistaken for "unauthenticated"."""
        store = getattr(self.gateway, "store", None) if self.gateway is not None else None
        if store is None:
            return []
        ids = getattr(store, "key_ids", None)
        if callable(ids):
            try:
                return [i for i in (str(k) for k in ids()) if _printable_key_id(i)]
            except Exception:  # noqa: BLE001 - a status call must not raise
                return []
        lister = getattr(store, "list", None)
        if not callable(lister):
            return []
        try:
            records = lister(include_revoked=False)
        except TypeError:
            try:
                records = lister()
            except Exception:  # noqa: BLE001
                return []
        except Exception:  # noqa: BLE001
            return []
        out: List[str] = []
        for record in records:
            usable = getattr(record, "is_usable", None)
            try:
                if callable(usable) and not usable():
                    continue
                identifier = str(getattr(record, "id", "") or "")
            except Exception:  # noqa: BLE001
                continue
            if _printable_key_id(identifier):
                out.append(identifier)
        return out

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
        """Stop everything this session started. Idempotent, safe twice, and it never raises.

        **Order matters and is enforced with ``finally``, not with hope.** The gateway goes first:
        it is the thing holding a listening socket and a pool of request threads, and stopping the
        model server underneath a live front door means in-flight requests fail with a 502 while the
        port stays open to take more. Then the runtime, which is the thing holding the GPU. Then the
        ``--api-key-file``, which is a plaintext secret on disk that has no reason to outlive the
        process that was reading it.

        Each step is in the ``finally`` of the one before, so a step that throws — a gateway whose
        shutdown wedges, an adapter whose ``stop`` raises on a dead pid — cannot cost the user the
        steps after it. **Leaking the VRAM because the socket close failed is the exact outcome this
        shape exists to prevent.**

        Never raising is a hard requirement rather than politeness: this runs in ``__exit__`` and in
        ``finally`` blocks while another exception is propagating, and an exception raised here
        would replace the error the user actually needs to see."""
        if self._stopped:
            return
        self._stopped = True
        try:
            self._stop_gateway()
        finally:
            try:
                self._stop_upstream()
            finally:
                self._remove_api_key_file()

    def _stop_gateway(self) -> None:
        """Stop the front door. Never raises; the reference is kept so status can still say where.

        The :class:`~forgeloop.fleet.gateway.Gateway` is left on the session deliberately. Its own
        ``stop`` is idempotent and it reports ``is_running`` correctly afterwards, so keeping it
        means a post-mortem ``describe()`` still names the endpoint that existed — where clearing it
        would make a stopped session indistinguishable from one that never had a gateway."""
        gateway = self.gateway
        if gateway is None:
            return
        try:
            gateway.stop()
        except Exception:  # noqa: BLE001
            LOG.debug("session: the gateway raised while stopping; continuing to the runtime",
                      exc_info=True)

    def _stop_upstream(self) -> None:
        """Stop the model server process. Never raises.

        Separate from :meth:`stop` because the autotuner stops and relaunches the runtime **inside**
        a live session: it must take down the process without also tearing down the gateway or
        deleting the key file the next launch is about to need."""
        try:
            self.adapter.stop(self.handle)
        except Exception:  # noqa: BLE001 - stop() runs in finally blocks; it must not throw
            pass

    def _remove_api_key_file(self) -> None:
        """Delete the upstream's key file, if this session wrote one. Never raises.

        Deliberately last, and deliberately not earlier: llama-server reads the file once at
        startup, so it *could* be removed the moment the server is ready — which would shrink the
        window in which a plaintext key exists on disk from the session's lifetime to a few seconds.
        It is not, because the recovery ladder and the autotuner both relaunch the same server
        against the same file, and a file deleted at first readiness would make the second launch
        come up unauthenticated (or, with the guard in
        :meth:`forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter.launch`, refuse to come up at all).
        The exposure is a 0600 file inside a 0700 directory for as long as the model is running;
        the alternative was a lock that silently fell off on the first retry.

        The import is inside the ``try`` on purpose. This is the LAST step of :meth:`stop`'s
        ``finally`` chain, so anything it raises — including an ``ImportError`` from a runtimes
        module that failed to load — would escape ``stop()`` itself and break the one promise the
        method makes to every ``with`` block and every exception handler that calls it."""
        if self.api_key_file is None:
            return
        try:
            from forgeloop.fleet.runtimes.llamacpp import remove_api_key_file

            remove_api_key_file(self.api_key_file)
        except Exception:  # noqa: BLE001 - stop() must not raise, and this is its last step
            LOG.warning("session: could not remove the api key file %s; it holds a plaintext key "
                        "for a server that is no longer running", self.api_key_file, exc_info=True)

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
            anthropic_base_url=self.anthropic_base_url,
            auth_required=self.auth_required,
            key_ids=self.key_ids(),
            upstream_locked=self.api_key_file is not None,
        )
        if self.gateway is not None:
            try:
                st.gateway_base_url = str(self.gateway.base_url)
            except Exception:  # noqa: BLE001 - an unstarted gateway has no port; not a status error
                st.gateway_base_url = ""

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
        if self.gateway is not None:
            # Deliberately no key. The key was printed once, at creation, by whoever minted it; a
            # `describe()` that reprinted it would put it in every terminal scrollback and every
            # transcript that ever captured this block.
            out += [
                "",
                "To use it from other software:",
                f"  OpenAI-compatible tools   base URL {self.openai_base_url}",
                f"  Anthropic-SDK tools       base URL {self.anthropic_base_url}",
            ]
            if self.auth_required:
                ids = ", ".join(self.key_ids()) or "none active"
                out.append(f"  both need an API key      active key ids: {ids}")
            else:
                out.append("  no API key required       loopback only — every process on this "
                           "machine can use it")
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
    gateway: bool = False,
    api_keys: Optional[Any] = None,
    host: Optional[str] = None,
    gateway_port: int = 0,
    allow_remote: bool = False,
    upstream_auth: bool = True,
    rng: Optional[Callable[[int], str]] = None,
    gateway_log: Optional[Callable[[str], None]] = None,
    hardware_now: Optional[Any] = None,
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

    **The gateway options, and the fact that every one of them defaults to what happened before.**
    With ``gateway=False`` (the default) not one line below behaves differently than it did in Batch
    13: one unauthenticated model server on ``127.0.0.1``, no listener, no key, no file, no thread.

    ``gateway``
        Put :class:`forgeloop.fleet.gateway.Gateway` in front of the runtime. It is started **after**
        the model is healthy and after any tuning, because its upstream is fixed at construction and
        the tuner relaunches the server.
    ``api_keys``
        What the gateway authenticates against. Either a **keystore** (anything with
        ``verify(presented)``, i.e. :class:`forgeloop.fleet.keys.KeyStore` — use this when keys must
        survive the process or be revocable while it runs) or a **sequence of plaintext keys**, which
        are hashed into an :class:`EphemeralKeyStore` and whose strings are not retained. ``None``
        means an unauthenticated gateway, which is only allowed on a loopback bind and is a
        deliberate, narrow convenience — it adds the Anthropic shape to a local endpoint that was
        already open to everything on the machine.
    ``host`` / ``gateway_port``
        Where the gateway binds. Default ``127.0.0.1`` and an OS-assigned port (read back after
        binding, so :attr:`Session.openai_base_url` always names a port that exists). A routable
        ``host`` additionally requires ``allow_remote=True`` **and** at least one key; the refusal
        says what would have been published and to whom, and the notice is logged before the socket
        is opened rather than after.
    ``upstream_auth``
        Also lock llama-server itself with a ``--api-key-file`` (default on, and only when the
        gateway is on — without a gateway there would be nothing holding the credential, so
        ForgeLoop would be bolting a door it could not then open). The key is minted here, is
        **separate from any client key**, and never leaves this machine: the gateway presents it
        upstream and a compromised upstream therefore learns nothing about who is calling.
    ``rng``
        The entropy source for that internal key, defaulting to :func:`secrets.token_urlsafe`.
        Injectable so a test is deterministic; a caller that injects one owns the strength of what
        comes out (see :func:`forgeloop.fleet.keys.generate`).
    ``gateway_log``
        A ``log(message)`` callable for the gateway's access lines. Its output is scrubbed of
        anything key-shaped by the gateway itself before it is called.
    ``hardware_now``
        A :class:`~forgeloop.fleet.types.HardwareProfile` describing the machine **as it is at this
        instant**, used only by :func:`recheck_residency` to re-judge the mmap decision against
        current free memory before the model is loaded. ``None`` (the default) means ForgeLoop takes
        its own cheap memory-only snapshot — see :func:`refresh_memory` for what that costs and what
        it deliberately does not refresh. The recheck happens AFTER ``ensure_model``, which is the
        point: a 17 GiB download is the longest gap between a plan and its launch, and it is exactly
        when the memory picture moves. Any change is narrated onto :attr:`Session.notes`, in the
        recovery ladder's register, because a launch that does not match the plan the user just read
        has to say so.

    Every one of these raises :class:`~forgeloop.fleet.types.FleetError` **before the model is
    loaded** when the combination cannot mean anything — a routable host without keys, ``api_keys``
    without ``gateway=True``, a single string where a list of keys was meant. Validating first
    matters: discovering a typo after a two-minute model load, with a server left running, is how a
    tool teaches people to distrust it.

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

    # Before the model load, not after it: a two-minute wait followed by "that host needs a key" is
    # a worse experience than the same sentence one millisecond in, and it leaves nothing running.
    options = _resolve_gateway_options(
        gateway=gateway, api_keys=api_keys, host=host, gateway_port=gateway_port,
        allow_remote=allow_remote, upstream_auth=upstream_auth,
    )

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

    if options.enabled and not config.extra.get("jinja"):
        # A gateway exists to serve OTHER software, and other software sends TOOL DEFINITIONS.
        #
        # Without `--jinja`, llama-server compiles each tool's JSON schema into a GBNF grammar for
        # constrained decoding, and a realistic toolset overruns its complexity ceiling:
        #   parse: error parsing grammar: number of rules that are going to be repeated multiplied
        #   by the new repetition exceeds sane defaults
        #   send_error: Failed to initialize samplers: failed to parse grammar
        # Observed here with Claude Code (~15 tools) against Qwen3-4B: every single request failed
        # with HTTP 400. `--jinja` makes llama.cpp use the MODEL'S OWN chat template for tool
        # calling instead of building that grammar, which is what the tool-capable templates are
        # for and what every tool-using client needs.
        #
        # Scoped to the gateway path on purpose: `--jinja` changes which chat template is applied,
        # so it is a real behaviour change and the default single-user path (no gateway, ForgeLoop's
        # own provider talking to it) keeps today's behaviour byte for byte. A build without the
        # flag drops it with a note rather than failing — `build_argv` already gates on caps.
        config = replace(config, extra={**config.extra, "jinja": "1"})

    # Here and not earlier: `ensure_model` above may have just spent minutes downloading gigabytes,
    # and the memory picture a plan was made against is at its most stale immediately after that.
    # Here and not later: the flag this can change is a load-time flag, so it has to be decided
    # before the process that reads it is spawned.
    config, residency_notes = recheck_residency(the_plan, config, hardware_now=hardware_now)

    key_file, upstream_key, lock_notes = _install_upstream_lock(
        launch, enabled=options.enabled and options.upstream_auth, rng=rng)
    launch = _with_api_key_file(launch, key_file)

    try:
        handle, attempts, recovery_log = _launch_with_recovery(
            launch, config, the_plan, max_attempts=max_launch_attempts
        )
    except BaseException:
        # Nothing is running, so the plaintext key on disk protects nothing and is only a secret
        # somebody could still read. It goes now rather than at a stop() that will never be called.
        _drop_api_key_file(key_file)
        raise

    session = Session(plan=the_plan, adapter=adapter_obj, handle=handle, config=handle.config,
                      recovery_log=recovery_log, attempts=attempts, api_key_file=key_file)
    for note in handle.dropped:
        session.notes.append(f"this build does not support {note}; ForgeLoop left it out")
    session.notes.extend(residency_notes)
    session.notes.extend(lock_notes)
    if key_file is not None and _api_key_flag_was_dropped(handle):
        # The build has no --api-key-file, so the file was written and never read. Keeping it would
        # leave a plaintext key on disk protecting nothing at all.
        _drop_api_key_file(key_file)
        session.api_key_file = None
        upstream_key = None
        session.notes.append(
            "the model server itself is UNAUTHENTICATED: this llama.cpp build has no "
            "--api-key-file, so any process on this machine can reach it directly on its loopback "
            "port. The gateway still authenticates the port it binds")

    if autotune_budget_s > 0 and benchmarker is not None:
        try:
            _tune_in_place(session, launch, the_plan, budget_s=autotune_budget_s,
                           benchmarker=benchmarker, store=store,
                           max_launch_attempts=max_launch_attempts, clock=clock)
        except BaseException:
            # Same rule as the gateway below: a `start()` that raises must not leave a process
            # holding VRAM or a plaintext key on disk. `stop()` is idempotent and never raises, so
            # the error the caller sees is still the one that actually happened.
            session.stop()
            raise

    if options.enabled:
        # Last, and with the upstream healthy — see the module docstring for why this cannot happen
        # before the tuner, and why a failure here must take the runtime down with it.
        try:
            _attach_gateway(session, options, upstream_api_key=upstream_key, log=gateway_log)
        except BaseException:
            session.stop()
            raise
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
# The front door: options, the upstream lock, and the gateway itself
# =============================================================================================
@dataclass(frozen=True)
class _GatewayOptions:
    """The validated answer to "what front door, where, guarded by what?".

    Frozen and built in one place (:func:`_resolve_gateway_options`) so that every refusal happens
    at one moment — before the model loads — and nothing downstream has to re-derive, for example,
    whether authentication is required from the presence of a store."""

    enabled: bool = False
    store: Optional[Any] = None
    host: str = DEFAULT_GATEWAY_HOST
    port: int = 0
    allow_remote: bool = False
    upstream_auth: bool = True

    @property
    def require_auth(self) -> bool:
        """A gateway demands a key exactly when it has something to check one against."""
        return self.store is not None


def _resolve_gateway_options(*, gateway: bool, api_keys: Any, host: Optional[str],
                             gateway_port: int, allow_remote: bool,
                             upstream_auth: bool) -> _GatewayOptions:
    """Validate the gateway arguments and turn ``api_keys`` into a keystore. Raises early.

    Two classes of refusal, and they are refusals rather than warnings for different reasons.

    **Options that would silently do nothing.** ``api_keys`` or ``host`` or ``gateway_port`` without
    ``gateway=True`` is a caller who believes they have configured authentication and has not. The
    kind thing is not to guess what they meant — enabling the gateway on their behalf would open a
    listening socket nobody asked for — it is to say the option had no effect and name the flag that
    gives it one.

    **Options that would publish a model.** A non-loopback ``host`` needs ``allow_remote=True`` and
    at least one key. :class:`~forgeloop.fleet.gateway.Gateway` enforces this itself and would
    refuse a few lines later; it is enforced here as well so the refusal arrives *before* a model
    load rather than after one, and because a security gate that exists in one place is a security
    gate that moves the day somebody refactors the other."""
    enabled = bool(gateway)
    wants = [name for name, given in (("api_keys", api_keys is not None),
                                      ("host", host is not None),
                                      ("gateway_port", int(gateway_port or 0) != 0),
                                      ("allow_remote", bool(allow_remote))) if given]
    if not enabled:
        if wants:
            raise FleetError(
                f"{', '.join(wants)} only mean something with gateway=True, and ForgeLoop will not "
                "start a listener you did not ask for. Pass gateway=True (or `forgeloop fleet "
                "serve <model> --api-key`) to get an authenticated endpoint")
        return _GatewayOptions()

    store = _resolve_keystore(api_keys)
    bind_host = str(host or DEFAULT_GATEWAY_HOST).strip() or DEFAULT_GATEWAY_HOST

    try:
        from forgeloop.fleet.gateway.server import is_loopback_host
    except Exception as exc:  # noqa: BLE001 - a FleetError here, not an ImportError from a helper
        raise FleetError(
            f"the fleet gateway could not be imported ({type(exc).__name__}: {exc}), so ForgeLoop "
            f"cannot put an authenticated endpoint in front of this model") from exc

    if not is_loopback_host(bind_host):
        if not allow_remote:
            raise FleetError(
                f"refusing to bind {bind_host!r}: that address is reachable from other machines on "
                "your network, and anyone who can route to it could use this model. Pass "
                "allow_remote=True to do it deliberately")
        if store is None:
            raise FleetError(
                f"refusing to bind {bind_host!r} with no API keys: that would put an "
                "unauthenticated model server on the network, where anyone who can route to this "
                "machine can spend its GPU and read whatever it is asked. Issue a key first "
                "(`forgeloop fleet keys create`) and pass it as api_keys=")
    return _GatewayOptions(enabled=True, store=store, host=bind_host, port=int(gateway_port or 0),
                           allow_remote=bool(allow_remote), upstream_auth=bool(upstream_auth))


def _resolve_keystore(api_keys: Any) -> Optional[Any]:
    """``api_keys`` -> something the gateway can call ``verify`` on, or ``None``.

    Three accepted shapes, in the order they are checked:

    * A **keystore** — anything exposing ``verify(presented)``, which is what
      :class:`forgeloop.fleet.keys.KeyStore` is. Used as-is, because the whole point of passing one
      is that it is the store ``forgeloop fleet keys revoke`` writes to.
    * A **bare callable** with that signature, which the gateway also documents as acceptable.
    * A **sequence of plaintext keys**, hashed into an :class:`EphemeralKeyStore`.

    A single ``str`` is refused **by type**, not left to the checks downstream. Python would iterate
    it character by character; today every one of those characters is caught by the length floor in
    :func:`_clean_supplied_key`, so the visible result is a baffling complaint about ``api_keys[0]``
    being one character long — and if that floor were ever relaxed, the same missing pair of
    brackets would quietly build a store of single-character keys. Refusing the type gives the
    clearer error *and* does not depend on another check staying where it is."""
    from collections.abc import Mapping as _Mapping

    if api_keys is None:
        return None
    if isinstance(api_keys, (str, bytes, bytearray)):
        raise FleetError(
            "api_keys is a single string; pass a list of keys (a bare string is iterated character "
            "by character, so one key would arrive here as dozens of one-character ones)")
    if isinstance(api_keys, _Mapping):
        # `list({"laptop": "fl-..."})` is `["laptop"]`. Without this, a caller who spelled their
        # keys as name -> key would end up authenticating against the NAMES, which is both wrong
        # and silent — the labels are usually long enough to pass every other check here.
        raise FleetError(
            "api_keys is a mapping; pass just the keys (a mapping would be iterated over its NAMES, "
            "and the names would become the credentials). Use list(mapping.values()) if that is "
            "what you meant")
    verify = getattr(api_keys, "verify", None)
    if callable(verify):
        return api_keys
    if callable(api_keys):
        return api_keys
    try:
        items = list(api_keys)
    except TypeError as exc:
        raise FleetError(
            f"api_keys must be a keystore or a sequence of plaintext keys, got "
            f"{type(api_keys).__name__}") from exc
    if not items:
        raise FleetError(
            "api_keys is empty. Pass at least one key, or omit api_keys entirely for an "
            "unauthenticated loopback gateway — an empty list must not quietly mean 'no auth'")
    return EphemeralKeyStore(items)


def _accepts_api_key_file(launch: Callable[..., Any]) -> bool:
    """Can this launcher be handed an ``api_key_file=``? Asked, not assumed.

    :meth:`forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter.launch` accepts it; the stub adapters
    for runtimes the fleet cannot drive yet do not, and neither does the one-argument callable a
    test injects as ``launcher``. Passing the keyword blindly would turn "this runtime has no
    upstream lock" into a ``TypeError`` from inside a launch — a confusing failure for an optional
    hardening layer.

    A signature that cannot be read at all (a C callable, an exotic wrapper) counts as **not**
    accepting: the cost of a false negative is a note saying the second lock is unavailable, and the
    cost of a false positive is a crash on the launch path."""
    try:
        signature = inspect.signature(launch)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.name == "api_key_file" or param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _install_upstream_lock(launch: Callable[..., Any], *, enabled: bool,
                           rng: Optional[Callable[[int], str]]) -> Tuple[Optional[Path],
                                                                        Optional[str], List[str]]:
    """Mint the internal key and write it where llama-server can read it once, at startup.

    Returns ``(path, plaintext, notes)``. The plaintext is a **return value, not a field on
    anything**: the only copies that exist afterwards are the caller's local variable, the 0600 file
    the child process reads, and the :class:`~forgeloop.fleet.gateway.Gateway` that presents it
    upstream. It is never written to the keystore (this key is issued to nobody), never logged, and
    never put on a command line.

    Every failure here is a **note, not an exception**, and the direction is deliberate: this is the
    second lock. A machine where the file cannot be written, or a runtime whose launcher cannot be
    given one, still gets the gateway — which is the lock that authenticates clients, enforces
    revocation and is the one the user actually asked for. Failing the whole session because a
    defence-in-depth measure was unavailable would trade a working endpoint for a hardening step,
    and the note says plainly what is missing so the trade is visible."""
    if not enabled:
        return None, None, []
    if not _accepts_api_key_file(launch):
        return None, None, [
            "the model server itself is UNAUTHENTICATED: this launcher does not accept an "
            "--api-key-file, so anything on this machine can reach the model directly on its "
            "loopback port. The gateway still authenticates the port it binds"
        ]
    try:
        from forgeloop.fleet.runtimes.llamacpp import install_api_key_file, sweep_api_key_files

        record, plaintext = keys_mod.generate(UPSTREAM_KEY_NAME, rng=rng)
        path = install_api_key_file([plaintext], key_id=record.id)
    except (FleetError, OSError, ImportError) as exc:
        # `exc` here can only be about a path, a permission or a shape — keys.py guarantees its own
        # exceptions never carry a plaintext, and nothing above puts one in a message.
        return None, None, [
            f"the model server itself is UNAUTHENTICATED: ForgeLoop could not write its "
            f"--api-key-file ({type(exc).__name__}: {exc}). The gateway still authenticates the "
            f"port it binds"
        ]
    # A session that died without running stop() — taskkill, a power cut, an OOM kill — leaves its
    # plaintext key file behind, and nothing else ever removes it: the run directory is deliberately
    # outside the cache subdirs `fleet cache clear` owns, so that file is residue for good. Sweeping
    # here puts the cleanup on the one command that proves the fleet is in use, and `keep=path`
    # makes it impossible for the sweep to delete what was just written.
    #
    # Outside the try above, and swallowing everything, deliberately: this is housekeeping. A sweep
    # that failed must not turn a working locked launch into an unlocked one, which is exactly what
    # falling into that `except` would do.
    try:
        sweep_api_key_files(keep=path)
    except Exception:  # noqa: BLE001 - housekeeping must never fail a launch
        LOG.debug("session: could not sweep abandoned api key files", exc_info=True)
    return path, plaintext, []


def _with_api_key_file(launch: Callable[..., Any],
                       path: Optional[Path]) -> Callable[[InferenceConfig], RuntimeHandle]:
    """Bind ``api_key_file`` onto the launcher, so every launch in this session carries the lock.

    Wrapping rather than passing at the call site is what makes the recovery ladder and the
    autotuner correct by construction: both relaunch through this same callable, so a configuration
    that shrinks after an OOM, and a tuned winner relaunched twenty minutes later, are locked
    exactly as the first attempt was. A call-site argument would have had to be threaded through
    three functions and would have been forgotten in one of them."""
    if path is None:
        return launch

    def locked(config: InferenceConfig) -> RuntimeHandle:
        return launch(config, api_key_file=path)

    return locked


def _drop_api_key_file(path: Optional[Path]) -> None:
    """Remove a key file on a path that will never reach :meth:`Session.stop`. Never raises."""
    if path is None:
        return
    try:
        from forgeloop.fleet.runtimes.llamacpp import remove_api_key_file

        remove_api_key_file(path)
    except Exception:  # noqa: BLE001 - cleanup during failure handling must not mask the failure
        LOG.debug("session: could not remove %s during cleanup", path, exc_info=True)


def _api_key_flag_was_dropped(handle: RuntimeHandle) -> bool:
    """Did the build refuse ``--api-key-file``, leaving the upstream open?

    Read off the handle's own ``dropped`` list — the record the command builder writes when a flag
    the configuration asked for is not in this build's ``--help`` — rather than by re-probing
    capabilities, so the answer is about the command that actually ran."""
    from forgeloop.fleet.runtimes.llamacpp import API_KEY_FLAG

    return any(str(entry).startswith(API_KEY_FLAG) for entry in (handle.dropped or ()))


def _make_translator(session: "Session") -> Tuple[Optional[Any], str]:
    """The Anthropic shape mapping for ``/v1/messages``, or ``(None, why-not)``.

    The model id handed to the translator is the same one
    :func:`forgeloop.fleet.gateway.server.normalize_model_id` derives for ``GET /v1/models`` — the
    GGUF file's stem — so a client that lists models and then names one is naming the thing the
    translator will send upstream. Falling back to the plan's display name keeps that true for a
    runtime whose model path is not a file.

    A missing or broken translator module is a note, never a failure: without one ``/v1/messages``
    answers 501 with an explanation and every OpenAI route is untouched, which is a much better
    outcome than refusing to serve at all."""
    try:
        from forgeloop.fleet.gateway.anthropic import GatewayTranslator
        from forgeloop.fleet.gateway.server import normalize_model_id
    except Exception as exc:  # noqa: BLE001 - an optional shape must not take the endpoint down
        return None, (f"the Anthropic endpoint (/v1/messages) is unavailable: {type(exc).__name__}: "
                      f"{exc}. OpenAI-shaped clients are unaffected")
    model_id = normalize_model_id(str(session.config.model_path or "")) or session.model_name
    return GatewayTranslator(model=model_id), ""


def _attach_gateway(session: "Session", options: _GatewayOptions, *,
                    upstream_api_key: Optional[str],
                    log: Optional[Callable[[str], None]]) -> None:
    """Construct the gateway, say out loud what it exposes, start it, and attach it to ``session``.

    The order inside is the security-relevant part. The exposure notice is emitted **before**
    :meth:`~forgeloop.fleet.gateway.Gateway.start` opens the socket, not after, because a line that
    appears after the fact is a record rather than a warning. It goes to the caller's ``log``, to
    this module's logger at WARNING (so it is visible even with no log callable — this is the one
    thing in this module worth interrupting somebody about) and onto ``session.notes``, so it also
    appears in ``status()`` and ``describe()`` long after the terminal has scrolled.

    ``session.gateway`` is assigned **only after ``start()`` returns**. A gateway that failed to bind
    must never be reachable from the session, because every URL property would then report an
    address nothing is listening on — and the caller of :func:`start` is about to stop the runtime
    and re-raise anyway.

    The upstream is ``session.base_url``: the runtime's own loopback address, fixed here, at
    construction, once. Nothing from a request ever reaches it — that is the property that keeps
    this from being an open forward proxy, and it is enforced by the gateway itself."""
    try:
        from forgeloop.fleet.gateway import Gateway
    except Exception as exc:  # noqa: BLE001 - report the real reason, not an AttributeError later
        raise FleetError(
            f"the fleet gateway could not be imported ({type(exc).__name__}: {exc}), so ForgeLoop "
            f"cannot put an authenticated endpoint in front of this model") from exc

    translator, translator_note = _make_translator(session)
    if translator_note:
        session.notes.append(translator_note)

    gw = Gateway(
        session.base_url,
        options.store,
        host=options.host,
        port=options.port,
        require_auth=options.require_auth,
        translator=translator,
        upstream_api_key=upstream_api_key,
        allow_remote=options.allow_remote,
        log=log,
    )

    notice = gw.exposure_notice()
    session.notes.append(notice)
    from forgeloop.fleet.gateway.server import is_loopback_host

    if not is_loopback_host(options.host):
        # Through the module logger and not through `log`: the gateway itself writes an "EXPOSURE:"
        # line to that callable immediately before it binds, and printing the same sentence twice
        # teaches people to skim it. What the logger adds is a warning for the caller who passed no
        # log callable at all — this is the one event in this module worth interrupting somebody
        # about, and it must not depend on the caller having wired up logging.
        LOG.warning("forgeloop fleet is about to publish a model server: %s", notice)

    gw.start()
    session.gateway = gw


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
# Launch-time residency — the one planning input that moves while nobody is looking
# =============================================================================================
def _silent_runner(cmd: Sequence[str], timeout: float = 0.0) -> str:
    """A :data:`forgeloop.fleet.hardware.Runner` that runs nothing and reports nothing.

    Used by :func:`refresh_memory` to reach the OS's own memory-status call without paying for the
    subprocess probes that surround it in :func:`forgeloop.fleet.hardware.detect`. Every collector
    in that function is individually wrapped, so a runner that returns ``""`` costs those collectors
    their fields and nothing else — which is exactly the trade we want here, because the only field
    being refreshed is one this runner is not involved in obtaining."""
    return ""


def refresh_memory(previous: Any, *, detect: Optional[Callable[[], Any]] = None) -> Optional[Any]:
    """``previous`` with CURRENT RAM figures, or ``None`` when they could not be re-read.

    **Why only the memory, and why a second detector.** Between the moment a plan is made and the
    moment it launches, exactly one of its inputs can change: how much RAM is free. The GPU does not
    shrink, the model file does not change size, the layer count is a property of the architecture.
    Re-running the whole of :func:`forgeloop.fleet.hardware.detect` to learn one number costs
    ~4.8 s on the ForgeLoop development machine (measured: a PowerShell CIM query, ``nvidia-smi``,
    and a volume probe), which is a real tax on every launch to refresh a field none of those three
    tools supplies.

    So the default probe calls ``detect(quick=True)`` with a runner that executes nothing
    (:func:`_silent_runner`) and with NVML disabled. On Windows the totals come from
    ``GlobalMemoryStatusEx`` through ctypes and on Linux from ``/proc/meminfo``; neither goes through
    the runner, so both stay accurate while every subprocess collector is skipped — 0.48 s on the
    same machine, and the great majority of that is import time paid once.

    **The honest limit.** On macOS the figures come from ``sysctl``/``vm_stat``, which the silent
    runner does not run, so the cheap probe returns zeros there. That is detected rather than
    believed: a probe that reports no total and no available memory returns ``None``, the caller
    skips the recheck and says so, and nothing is decided against a fabricated snapshot. A caller on
    such a platform (or one that wants the full picture) passes its own ``detect``.

    Only :attr:`~forgeloop.fleet.types.HardwareProfile.memory` is transplanted onto ``previous``.
    Keeping the plan's CPU, GPU, storage and interconnect records is not laziness — those fields are
    what every OTHER number in the plan was computed against, and swapping in a half-populated
    snapshot of them would silently re-base the estimate this function exists to re-judge."""
    probe = detect
    if probe is None:
        def probe() -> Any:  # type: ignore[misc]
            from forgeloop.fleet import hardware as hardware_mod

            return hardware_mod.detect(quick=True, runner=_silent_runner, use_nvml=False)
    try:
        fresh = probe()
    except Exception:  # noqa: BLE001 - a probe that fails means "we could not look", never a crash
        return None
    memory = getattr(fresh, "memory", None)
    if memory is None:
        return None
    if int(getattr(memory, "total_bytes", 0) or 0) <= 0 \
            and int(getattr(memory, "available_bytes", 0) or 0) <= 0:
        # The probe ran and learned nothing (a platform whose memory figures come from a tool the
        # silent runner did not run). Reporting zeros as "current" would classify every
        # configuration as OVER and pass --no-mmap to a machine with 128 GiB free.
        return None
    if previous is None:
        return fresh
    try:
        return replace(previous, memory=memory)
    except Exception:  # noqa: BLE001 - a caller-supplied profile shape we cannot rebuild
        return None


def recheck_residency(
    the_plan: Plan,
    config: InferenceConfig,
    *,
    hardware_now: Any = None,
) -> Tuple[InferenceConfig, List[str]]:
    """Re-judge the mmap decision against memory as it is NOW. ``(config, narration)``.

    **The problem, in one sentence: a plan made when 20 GiB was free may launch when 14 GiB is.**
    Every other input to a plan is stable. Available RAM is a snapshot of what the rest of the
    machine happens to be doing, and the gap between planning and launching — a consent prompt, a
    17 GiB download, a runtime install — is exactly the window in which a user opens a browser,
    starts a build, or leaves a previous model running. That gap decides one flag, and on this
    repository's development machine that flag is worth about twenty times the PREFILL throughput:
    same model, same flags, 11.2 tok/s with mmap against 231.6 with ``--no-mmap`` (and a smaller
    1.24x on decode), with no error, no warning and nothing in the log to attribute it to. So the decision is made twice — once at plan
    time so the user can see it, and once here so it is true.

    The re-judgement itself is :meth:`forgeloop.fleet.residency.ResidencyVerdict.recheck`, which is
    three comparisons against a resident set that was already computed and does not depend on free
    memory. The expensive part is the fresh snapshot, and :func:`refresh_memory` is why that is
    sub-second rather than five.

    **Nothing happens unless the VERDICT MOVED.** A configuration whose picture is unchanged is
    launched byte-identically, flag for flag, including a ``mmap`` setting that disagrees with the
    verdict — this function's remit is the *change* since planning, not a second opinion on a
    decision that was already made and printed.

    **When it did move, the two directions are not symmetric, and this follows
    :meth:`forgeloop.fleet.residency.ResidencyVerdict.recheck`'s own statement of that asymmetry.**
    A flip *to* ``--no-mmap`` is always taken: memory got tighter, and the cost of being wrong is a
    slower load, against a silent tenfold throughput loss for being wrong the other way. A flip *to*
    mmap — the machine freed up, so the original caution is no longer needed — is taken only when
    ``config.mmap`` still agrees with the PLAN-TIME verdict, i.e. when nobody has since overridden
    the flag by hand. Turning a user's explicit ``--no-mmap`` back on because a browser closed is
    not an adaptation, it is ignoring an instruction.

    **Every change is narrated, in the recovery ladder's register**: what the memory did, which way
    the verdict moved, and the reason in full
    (:meth:`~forgeloop.fleet.residency.ResidencyVerdict.describe_change`). A launch that does not
    match the plan printed two minutes ago must say so; that is the whole difference between a tool
    that adapts and a tool that is merely inconsistent.

    Returns the configuration to launch (``config`` itself when nothing changed) and a list of
    user-facing lines, which is empty in the common case where the picture did not move. Never
    raises: a model profile with no layer count cannot be sized, a machine whose memory cannot be
    re-read cannot be re-judged, and both of those are answers — the launch proceeds on the plan's
    own decision with one line saying why it was not revisited."""
    estimate = _estimate_or_none(the_plan, config)
    if estimate is None:
        return config, [
            "the load-time memory decision was not re-checked at launch: this model cannot be sized "
            "(no layer count was read from its metadata), so there is no resident set to judge "
            "against current memory. ForgeLoop is launching with the decision the plan made."
        ]

    try:
        placement = residency_mod.Placement.from_estimate(estimate)
        planned = residency_mod.decide(estimate, placement, the_plan.hardware)
    except FleetError as exc:
        return config, [f"the load-time memory decision was not re-checked at launch: {exc}"]

    fresh_hw = hardware_now if hardware_now is not None else refresh_memory(the_plan.hardware)
    if fresh_hw is None:
        return config, [
            "the load-time memory decision was not re-checked at launch: this machine's current "
            "free memory could not be re-read, and ForgeLoop will not re-judge a plan against a "
            "snapshot it does not have. Launching with the decision the plan made "
            f"({'mmap' if planned.use_mmap else '--no-mmap'}, {planned.state.value})."
        ]

    try:
        now = planned.recheck(fresh_hw)
    except FleetError as exc:
        return config, [f"the load-time memory decision was not re-checked at launch: {exc}"]

    if now.state is planned.state:
        return config, []

    lines = [
        "Memory moved between planning and launching, so ForgeLoop re-checked how the model will "
        "be loaded: " + now.describe_change(planned)
    ]
    changed = config
    if now.use_mmap and not bool(config.mmap) and not planned.use_mmap:
        # The machine freed up, but this configuration was not launched with the plan's own
        # decision — somebody chose --no-mmap deliberately. Report the change; do not undo them.
        lines.append(
            "    this configuration asks for --no-mmap explicitly, so ForgeLoop left it alone even "
            "though there is now room to map the file. Remove that setting to take the faster load."
        )
    else:
        changed = residency_mod.apply_to_config(config, now)
    if changed is not config:
        lines.append(
            f"    loading  {'mmap' if config.mmap else '--no-mmap'} (planned)  ->  "
            f"{'mmap' if changed.mmap else '--no-mmap'} (launching)"
        )
    advice = now.advice()
    if advice:
        lines.append(f"    {advice}")
    return changed, lines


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
    the recovery message is still worth printing without the before/after byte figures.

    ``chosen_model``, not ``model``: the plan's repo-level profile carries the format of whichever
    file's header was read, which on a multi-quant repo is the largest one. Sizing the launch-time
    residency recheck against it made the 30B's resident set 53 GB instead of 16.6 GB and the
    verdict OVER instead of TIGHT — a wrong answer about the exact configuration that was about to
    be launched, in the one function whose whole job is to re-judge it correctly."""
    model = getattr(the_plan, "chosen_model", None) or the_plan.model
    try:
        return memory_mod.estimate(model, config, the_plan.hardware)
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
    server is gone".

    It stops the **runtime only**, never the session. :meth:`Session.stop` also tears down the
    gateway and deletes the upstream's ``--api-key-file``, and both of those must survive a tune:
    the key file is what the very next launch is locked with (deleting it would make the tuned
    winner come up unauthenticated, or refuse to start), and a gateway — which by construction is
    started after this function has already returned — would be a listener closed halfway through a
    session that is still very much alive."""
    session._stop_upstream()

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
