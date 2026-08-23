r"""Fleet store — where ForgeLoop keeps weights, winning configs and measured benchmarks.

Everything upstream of this module is expensive: a download is gigabytes, a benchmark is minutes of
the user's wall clock, an autotune sweep is more. This module is the only reason the second
``forgeloop fleet serve`` is instant instead of a repeat of the first. It owns four things and nothing
else — no network, no subprocess, no GPU:

1. **The cache root and its layout.** :func:`cache_root` resolves one directory per platform, with
   ``FORGELOOP_HOME`` overriding everything. Path computation is PURE (no ``mkdir``, no ``stat``),
   so it is trivially testable for every OS from any OS — :func:`cache_root` takes an injectable
   ``env`` and ``system``, and the Windows test below runs on Linux and vice-versa. Directory
   creation is a separate, explicit call (:func:`ensure_layout`), because a function that answers
   "where would this live?" must not have the side effect of making it live there.

2. **Sharing the huggingface_hub cache.** The single most user-hostile thing a tool like this can do
   is re-download 30 GB that ``huggingface-cli`` already put on the disk. :func:`find_in_hf_cache`
   reads the standard ``models--org--name/snapshots/<sha>/`` layout directly — no ``huggingface_hub``
   import, no network, no API call — and follows the snapshot -> blob indirection to confirm the
   bytes are really there before claiming a hit. Note carefully WHICH path it returns: the
   **snapshot** path, not the blob it resolves to. The blob store names files by hash, so handing a
   runtime a blob path breaks two things at once — extension sniffing, and llama.cpp's discovery of
   sibling shards (``...-00002-of-00003.gguf`` is found by NAME in the same directory). The
   indirection is followed for VERIFICATION and offered separately via :func:`hf_blob_for`; the path
   we hand out is the one that still looks like a model.

3. **:class:`ConfigStore`** — the winning :class:`~forgeloop.fleet.types.InferenceConfig` for a
   (machine, model, runtime) triple, with the benchmark that won it. The subtle part is staleness.
   The cache key includes the runtime VERSION, because a llama.cpp upgrade genuinely changes what is
   optimal; but a version bump must not silently become a cold cache, so a miss on the exact key
   falls back to a same-runtime-different-version lookup and returns that entry flagged
   ``stale="runtime version changed b4142 -> b4300"``. The GPU driver version is deliberately NOT in
   the key (it moves under the user's feet, and the config usually still runs) but IS recorded, so an
   exact hit whose driver moved comes back flagged too. In both cases the caller gets a usable
   starting point AND a reason to re-validate, which is strictly more useful than either a silent hit
   or a silent miss.

4. **:class:`BenchStore`** — an append-only JSONL of measured results. Append-only because it is
   written after minutes of benchmarking and a rewrite-in-place is where those minutes get lost; and
   because one corrupt line loses one result instead of the file. :meth:`BenchStore.similar` answers
   "what do machines like mine get on this model?" over LOCAL data only, under a similarity rule that
   is documented in :func:`similarity_key` and deliberately strict. It returns ``None`` below
   :data:`MIN_SIMILAR_SAMPLES` samples, because a median over two runs is not a median, it is a
   coin-flip wearing a statistic's hat.

**Provenance discipline.** Nothing here invents a number. :class:`BenchSummary` reports only
percentiles OVER OBSERVED VALUES using the nearest-rank (type-1 inverse-CDF) definition — no
interpolation, so every figure printed was really measured on a real machine — and it carries its
own ``samples`` count so the reader can judge it. Honest limitation, stated plainly: with fewer than
about ten samples, nearest-rank p10 and p90 ARE the observed minimum and maximum. They describe the
spread we happened to see; they are not tail estimates and must not be presented as such.

**Telemetry policy.** :func:`telemetry_enabled` returns False unless the user explicitly opted in via
``FORGELOOP_TELEMETRY``. There is deliberately **no network upload code anywhere in this module** —
not disabled, not behind a flag, not present. :func:`redact` exists so that if a user ever chooses to
share a result, the shape of a shareable record is defined and reviewable in one place. It is an
ALLOWLIST, never a scrubber: it names the numeric fields that may leave the machine and drops
everything else, including ``BenchmarkResult.error`` (runtime error text can and does echo the
prompt) and any raw model path (which routinely contains the user's name). A denylist over free text
is a leak with a delay on it.
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import time
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import (
    Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union,
    get_args, get_origin, get_type_hints,
)

from forgeloop.fleet.types import (
    BenchmarkResult,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelFile,
    dc_from_dict,
    dc_to_dict,
)
from forgeloop.fleet.util import GIB, short_hash, write_json

LOG = logging.getLogger("forgeloop.fleet.cache")

EnvMap = Mapping[str, str]

# =============================================================================================
# Cache root and layout
# =============================================================================================

#: Subdirectories of the fleet cache root. Fixed set, created together by :func:`ensure_layout`.
#:
#: ``models``     downloaded weights (the big one)
#: ``runtime``    fetched/built inference binaries
#: ``benchmarks`` the append-only measured-results log
#: ``configs``    winning configurations per (machine, model, runtime)
#: ``metadata``   parsed GGUF headers, catalog snapshots, hardware profiles
#: ``logs``       captured runtime stdout/stderr from launches and benchmark runs
SUBDIRS: Tuple[str, ...] = ("models", "runtime", "benchmarks", "configs", "metadata", "logs")

#: Environment variable that relocates ALL ForgeLoop state. The fleet lives in its ``fleet``
#: subdirectory, so pointing FORGELOOP_HOME at a scratch directory isolates a test run completely.
HOME_ENV = "FORGELOOP_HOME"


def _env(env: Optional[EnvMap]) -> EnvMap:
    """The environment to read: the injected mapping, or the real one.

    Every environment-reading function in this module takes this parameter. Tests pass a literal
    dict instead of mutating ``os.environ``, which keeps them parallel-safe and lets one machine
    exercise all three platforms' path rules."""
    return os.environ if env is None else env


def _home(env: Optional[EnvMap] = None) -> Path:
    """The user's home directory, honoring an injected environment.

    Prefers ``USERPROFILE`` then ``HOME`` from the given mapping so an injected env fully determines
    the answer; falls back to :meth:`Path.home` only when neither is set."""
    e = _env(env)
    for var in ("USERPROFILE", "HOME"):
        val = e.get(var)
        if val:
            return Path(val)
    return Path.home()


def cache_root(env: Optional[EnvMap] = None, system: Optional[str] = None) -> Path:
    r"""Where the fleet keeps everything, as a pure path computation (nothing is created).

    Resolution order:

    1. ``$FORGELOOP_HOME/fleet`` — one switch relocates all ForgeLoop state, and the fleet is a
       subdirectory of it rather than a sibling, because it IS ForgeLoop state.
    2. Windows: ``%LOCALAPPDATA%\forgeloop\fleet`` (falling back to ``~\AppData\Local`` if
       LOCALAPPDATA is unset). Not ``%APPDATA%``: this is machine-local, regenerable data and has no
       business travelling with a roaming profile — a 30 GB roaming profile is a support ticket.
    3. macOS: ``~/Library/Application Support/forgeloop/fleet``.
    4. Otherwise: ``$XDG_DATA_HOME/forgeloop/fleet`` when XDG_DATA_HOME is set, else
       ``~/.forgeloop/fleet``.

    Note the deliberate asymmetry in (4): with no XDG_DATA_HOME we use ``~/.forgeloop``, NOT the
    XDG default ``~/.local/share``. That is the documented ForgeLoop cache root, it is where the
    rest of ForgeLoop's user-level state lives, and a user who has never heard of XDG can find it.

    ``system`` overrides :func:`platform.system` for tests; the empty/unknown value takes branch 4,
    which is the branch that degrades most gracefully on an unrecognised platform."""
    e = _env(env)
    override = e.get(HOME_ENV)
    if override:
        return Path(override) / "fleet"
    sysname = (system if system is not None else platform.system()).strip().lower()
    if sysname == "windows":
        local = e.get("LOCALAPPDATA")
        base = Path(local) if local else _home(e) / "AppData" / "Local"
        return base / "forgeloop" / "fleet"
    if sysname == "darwin":
        return _home(e) / "Library" / "Application Support" / "forgeloop" / "fleet"
    xdg = e.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "forgeloop" / "fleet"
    return _home(e) / ".forgeloop" / "fleet"


def ensure_layout(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Create the cache root and every entry of :data:`SUBDIRS`; return the root.

    Idempotent (``exist_ok=True``) and the ONLY function here that writes to the filesystem as a side
    effect of being asked a question. Callers that merely want to know a path use :func:`cache_root`
    or :func:`subdir`."""
    base = Path(root) if root is not None else cache_root(env)
    base.mkdir(parents=True, exist_ok=True)
    for name in SUBDIRS:
        (base / name).mkdir(parents=True, exist_ok=True)
    return base


def subdir(name: str, root: Optional[Path] = None, env: Optional[EnvMap] = None,
           create: bool = True) -> Path:
    """Return ``<cache_root>/<name>``, creating it unless ``create=False``.

    Raises :class:`~forgeloop.fleet.types.FleetError` for a name outside :data:`SUBDIRS`. That
    strictness is on purpose: a typo'd ``"benchmark"`` would otherwise silently create a second,
    permanently-empty directory next to ``benchmarks`` and the bug would present months later as
    "my results vanished"."""
    if name not in SUBDIRS:
        raise FleetError(f"cache.subdir: unknown subdirectory {name!r} (known: {list(SUBDIRS)})")
    path = (Path(root) if root is not None else cache_root(env)) / name
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Downloaded weights live here."""
    return subdir("models", root, env)


def runtime_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Fetched or built inference binaries live here."""
    return subdir("runtime", root, env)


def benchmarks_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """The append-only measured-results log lives here."""
    return subdir("benchmarks", root, env)


def configs_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Winning configurations live here."""
    return subdir("configs", root, env)


def metadata_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Parsed GGUF headers, catalog snapshots and hardware profiles live here."""
    return subdir("metadata", root, env)


def logs_dir(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """Captured runtime stdout/stderr lives here."""
    return subdir("logs", root, env)


# =============================================================================================
# huggingface_hub cache sharing
# =============================================================================================
def hf_cache_dir(env: Optional[EnvMap] = None) -> Path:
    """Locate the huggingface_hub blob cache WITHOUT importing huggingface_hub.

    Resolution mirrors ``huggingface_hub.constants``, newest name first:

    1. ``$HF_HUB_CACHE`` (the current variable)
    2. ``$HUGGINGFACE_HUB_CACHE`` (the legacy variable, still honored by the library)
    3. ``$HF_HOME/hub``
    4. ``$XDG_CACHE_HOME/huggingface/hub``
    5. ``~/.cache/huggingface/hub``

    We re-implement rather than import because importing ``huggingface_hub`` costs hundreds of
    milliseconds, drags in ``requests``, and would make a pure-stdlib package depend on an optional
    third-party library for a question that is four lines of path arithmetic. Honest limitation: if
    the library ever changes this precedence, we drift. That is a re-download at worst, never a
    wrong answer — :func:`find_in_hf_cache` verifies the bytes exist before claiming a hit."""
    e = _env(env)
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = e.get(var)
        if val:
            return Path(val)
    hf_home = e.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    xdg_cache = e.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "huggingface" / "hub"
    return _home(e) / ".cache" / "huggingface" / "hub"


def hf_repo_dirname(repo_id: str) -> str:
    """``"Qwen/Qwen2.5-Coder-7B"`` -> ``"models--Qwen--Qwen2.5-Coder-7B"``.

    The hub's on-disk escaping is exactly this: prefix by repo type, replace ``/`` with ``--``. Only
    the ``models`` type is handled — datasets and spaces do not hold weights we would launch."""
    return "models--" + str(repo_id).strip().strip("/").replace("/", "--")


def hf_repo_dir(repo_id: str, cache_dir: Optional[Path] = None,
                env: Optional[EnvMap] = None) -> Path:
    """The directory huggingface_hub would use for ``repo_id`` (may not exist)."""
    base = Path(cache_dir) if cache_dir is not None else hf_cache_dir(env)
    return base / hf_repo_dirname(repo_id)


def hf_snapshot_dirs(repo_id: str, cache_dir: Optional[Path] = None,
                     env: Optional[EnvMap] = None) -> List[Path]:
    """Snapshot directories for ``repo_id``, best candidate first, or ``[]``.

    Order is deliberate and deterministic: the commit named by ``refs/main`` comes first (that is
    the revision a plain ``hf download`` produced), then every other snapshot sorted by name. Sorted
    rather than newest-by-mtime because mtime is not preserved by every copy/restore tool, and a
    lookup that depends on it would answer differently after a backup restore."""
    repo = hf_repo_dir(repo_id, cache_dir, env)
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        return []
    try:
        candidates = sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.name)
    except OSError:
        return []
    head: List[Path] = []
    ref = repo / "refs" / "main"
    try:
        if ref.is_file():
            sha = ref.read_text(encoding="utf-8").strip()
            if sha:
                pinned = snaps / sha
                if pinned.is_dir():
                    head.append(pinned)
    except OSError:
        pass
    seen = {p.name for p in head}
    return head + [p for p in candidates if p.name not in seen]


def hf_blob_for(path: Path) -> Optional[Path]:
    """Resolve a snapshot entry to the real blob holding its bytes, or ``None``.

    Handles all three shapes the hub cache takes in the wild: a symlink into ``../../blobs/<etag>``
    (Linux/macOS), a real file (Windows without developer mode, where the library copies), and a
    BROKEN symlink (the blob was pruned by ``hf cache prune`` while the snapshot tree stayed). The
    broken case is the one that matters — it is invisible to a naive ``exists()`` on the link's
    string and would otherwise make us report a cache hit for bytes nobody has. A zero-byte target
    is also rejected: an empty file is never a weight."""
    p = Path(path)
    try:
        target = p.resolve() if p.is_symlink() else p
        if not target.is_file():
            return None
        if target.stat().st_size <= 0:
            return None
        return target
    except OSError:
        return None


def find_local_model(repo_id: str, filename: str) -> Optional[Path]:
    """The path to ``filename`` of ``repo_id`` if it is ALREADY on this disk, else ``None``.

    Two places, in the order that costs least: the ``huggingface_hub`` cache (whatever
    ``huggingface-cli`` or a ``transformers`` script already fetched — see
    :func:`find_in_hf_cache`), then the fleet's own model directory. Never touches the network.

    One function rather than one per caller. It used to be private to
    :mod:`forgeloop.fleet.session`, which meant :attr:`forgeloop.fleet.plan.Plan.download_bytes`
    could not consult it — so a plan for a model already sitting in the fleet's own cache still
    printed "First-time setup 2.3 GB to download, once", and ``serve`` asked the user to consent to
    a download that was never going to happen. The launcher skipped the fetch correctly; only the
    number was a lie.

    Returns the SNAPSHOT path for a hub-cache hit, never the blob path, for the reason
    :func:`find_in_hf_cache` documents at length: llama.cpp finds the other shards of a sharded
    model by name in the same directory."""
    name = Path(str(filename or "")).name
    if not str(repo_id or "").strip() or not name:
        return None
    try:
        hit = find_in_hf_cache(repo_id, filename)
    except Exception:  # noqa: BLE001 - an unreadable cache is a cache miss, never a failure
        hit = None
    if hit is not None and Path(hit).is_file():
        return Path(hit)
    try:
        own = models_dir() / hf_repo_dirname(repo_id) / name
    except Exception:  # noqa: BLE001
        return None
    return own if own.is_file() else None


def find_in_hf_cache(repo_id: str, filename: str, cache_dir: Optional[Path] = None,
                     env: Optional[EnvMap] = None) -> Optional[Path]:
    """Find an ALREADY-DOWNLOADED file in the huggingface_hub cache, or ``None``.

    This is the function that stops the fleet re-downloading what the user already has. It never
    touches the network and never imports ``huggingface_hub``: it walks
    ``<hub>/models--org--name/snapshots/<sha>/<filename>``, follows the symlink/blob indirection to
    prove the bytes are present and non-empty (see :func:`hf_blob_for`), and returns the SNAPSHOT
    path — not the blob.

    Returning the snapshot path is load-bearing, not cosmetic. The blob store names files by content
    hash, so a blob path has no ``.gguf`` extension and, worse, no siblings: llama.cpp locates the
    remaining parts of a sharded model by NAME in the same directory
    (``model-00002-of-00003.gguf``), which only works from the snapshot tree. Callers that want the
    physical file (to stat its true size, say) call :func:`hf_blob_for` on the result.

    ``filename`` may contain forward slashes (``"q4_k_m/model.gguf"`` is a real hub layout); it is
    split on ``/`` and joined per-platform, so the same catalog entry works on Windows."""
    parts = [p for p in str(filename).replace("\\", "/").split("/") if p and p != "."]
    if not parts or ".." in parts:
        # A ".." in a catalog-supplied filename is either a bug or an attempt to walk out of the
        # cache. Neither deserves a filesystem probe.
        return None
    for snap in hf_snapshot_dirs(repo_id, cache_dir, env):
        candidate = snap.joinpath(*parts)
        if hf_blob_for(candidate) is not None:
            return candidate
    return None


# =============================================================================================
# Keys
# =============================================================================================
def model_key(model: Union[str, ModelFile, Path]) -> str:
    """A stable identity for "which model file is this", preferring content over names.

    Returns ``"sha256:<64 hex>"`` when the bytes are known and ``"name:<normalized>"`` otherwise.
    Content first because it is the only identity that survives a rename and, more importantly, the
    only one that CHANGES when the bytes do — a re-quantized file republished under the same name is
    a different model, and a name-keyed cache would happily serve it the old config.

    Name normalization lowercases and converts ``\\`` to ``/`` so that ``C:\\Models\\x.gguf`` and
    ``c:/models/x.gguf`` are one key. It keeps the FULL string rather than the basename, because two
    different repos both shipping ``model.gguf`` are not the same model."""
    if isinstance(model, ModelFile):
        if model.sha256:
            return f"sha256:{str(model.sha256).strip().lower()}"
        name = f"{model.repo_id}/{model.filename}" if model.repo_id else str(model.filename)
        return "name:" + name.replace("\\", "/").strip().lower()
    text = str(model).strip()
    bare = text.lower()
    if len(bare) == 64 and all(c in "0123456789abcdef" for c in bare):
        return f"sha256:{bare}"
    if bare.startswith("sha256:") or bare.startswith("name:"):
        return bare
    return "name:" + text.replace("\\", "/").strip().lower()


def driver_signature(hardware: HardwareProfile) -> str:
    """A stable string describing the GPU DRIVER state of a machine.

    Sorted ``name=driver_version`` pairs joined by ``;`` — sorted because CUDA can permute device
    enumeration between boots, and an ordering-sensitive signature would report a phantom driver
    change every time it did. Empty string when there are no GPUs, which is itself a meaningful and
    stable value (a CPU-only machine's "driver state" never changes).

    This is NOT part of the hardware fingerprint (see
    :meth:`~forgeloop.fleet.types.HardwareProfile.fingerprint`, which excludes it deliberately): a
    driver update must not orphan a machine's whole cache. It is recorded alongside each entry so a
    hit can be flagged as worth re-validating."""
    pairs = sorted(f"{(g.name or '').strip()}={(g.driver_version or '').strip()}"
                   for g in hardware.gpus)
    return ";".join(pairs)


def config_cache_key(fingerprint: str, model: str, runtime_name: str, runtime_version: str) -> str:
    """The :class:`ConfigStore` key: hash of (machine, model, runtime name, runtime version).

    The runtime VERSION is in the key because a llama.cpp release genuinely moves the optimum — new
    kernels change how many layers fit and which flags help. The driver version is NOT (it changes
    often and rarely invalidates a config; it is recorded and reported as staleness instead)."""
    return short_hash(fingerprint, model, str(runtime_name).strip().lower(),
                      str(runtime_version).strip())


# =============================================================================================
# Forward-compatible decoding
# =============================================================================================
def _prune_unknown(cls: type, data: Any) -> Any:
    """Recursively drop keys that ``cls`` does not declare, so a NEWER cache file still loads.

    ``types.dc_from_dict`` is strict about unknown keys, and that is correct for a contract decoded
    from a file the user wrote. It is wrong for a cache written by a FUTURE ForgeLoop that added a
    field: the user upgrades, downgrades once to bisect a bug, and their benchmark history explodes.
    Caches are ours, disposable, and must never be the thing that breaks a rollback — so here, and
    only here, unknown keys are dropped (with a debug log) rather than raised on.

    Nested dataclass fields are pruned recursively; ``Optional[X]`` is unwrapped so an optional
    nested record is pruned too."""
    if not (is_dataclass(cls) and isinstance(cls, type)) or not isinstance(data, dict):
        return data
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        LOG.debug("cache: ignoring unknown field(s) %s for %s", unknown, cls.__name__)
    try:
        hints = get_type_hints(cls)
    except Exception:  # pragma: no cover - only if a hint fails to resolve
        hints = {}
    out: Dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            continue
        tp = hints.get(key)
        for arg in get_args(tp) if get_origin(tp) is not None else ():
            if is_dataclass(arg) and isinstance(arg, type):
                tp = arg
                break
        if is_dataclass(tp) and isinstance(tp, type):
            out[key] = _prune_unknown(tp, value)
        else:
            out[key] = value
    return out


def _lenient_from_dict(cls: type, data: Any) -> Any:
    """``dc_from_dict`` after :func:`_prune_unknown`. Still raises on a WRONG-TYPED known field.

    The asymmetry is the point: an extra field is a version skew we can survive, but a string where
    an int belongs is corruption and the caller (which quarantines) needs to hear about it."""
    return dc_from_dict(cls, _prune_unknown(cls, data))


def _utc_now() -> str:
    """An ISO-8601 UTC timestamp. The only clock read in this module; injectable at every call
    site that stamps a record, so tests never depend on wall time."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _quarantine(path: Path, text: str) -> Optional[Path]:
    """Move a corrupt file aside to ``<name>.corrupt-<hash>`` and return the new path.

    The suffix is a hash of the CONTENT, not a timestamp: re-reading the same corrupt file twice
    produces the same quarantine name instead of a growing pile of near-identical files, and the
    name is deterministic enough to assert on in a test. Failure to move is logged and swallowed —
    quarantine is a courtesy to whoever debugs this later, and it must never be the reason a cold
    cache turns into a crash."""
    try:
        dest = path.with_name(f"{path.name}.corrupt-{short_hash(text)}")
        os.replace(path, dest)
        LOG.warning("cache: quarantined corrupt file %s -> %s", path, dest.name)
        return dest
    except OSError as exc:  # pragma: no cover - depends on filesystem permissions
        LOG.warning("cache: could not quarantine corrupt file %s (%s)", path, exc)
        return None


# =============================================================================================
# ConfigStore
# =============================================================================================
#: Bumped when the on-disk shape of a config entry changes incompatibly. Written into every record
#: and into the file header, so a future loader can migrate instead of guess.
CONFIG_SCHEMA_VERSION = 1

CONFIG_FILENAME = "configs.json"


@dataclass
class ConfigEntry:
    """One remembered winner: the config, the benchmark that won it, and the world it won in.

    ``stale`` is DERIVED, never authoritative. :meth:`ConfigStore.get` fills it in on the copy it
    returns; :meth:`ConfigStore.put` always writes ``None``. If a value for it is ever read back
    from disk it is discarded — a staleness verdict computed against yesterday's machine is worse
    than no verdict, because it looks like today's."""

    key: str = ""
    hardware_fingerprint: str = ""
    model_key: str = ""
    runtime_name: str = ""
    runtime_version: str = ""
    driver_signature: str = ""
    config: InferenceConfig = field(default_factory=InferenceConfig)
    benchmark: BenchmarkResult = field(default_factory=BenchmarkResult)
    saved_at: str = ""
    schema_version: int = CONFIG_SCHEMA_VERSION
    stale: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConfigEntry":
        entry = _lenient_from_dict(cls, data)
        entry.stale = None  # never trust a persisted staleness verdict
        return entry


class ConfigStore:
    """Persisted winning configurations, keyed by (machine, model file, runtime name+version).

    Backed by ONE small JSON file rather than a file per entry: the whole store is a handful of
    kilobytes, a single :func:`~forgeloop.fleet.util.write_json` gives an atomic replace for free,
    and "list every config this machine has ever won" is a read instead of a directory walk.

    Every public method re-reads the file. That is deliberate: two ``forgeloop fleet`` processes
    (one benchmarking, one serving) are a normal situation, and an in-memory copy held across a
    benchmark would write back a stale view and silently drop the other process's entry. The file is
    small enough that the read is free, and read-modify-write plus an atomic replace is a good
    enough concurrency story for a single user's machine. It is NOT a database: two processes
    writing in the same millisecond can still have one win. Documented, not hidden."""

    def __init__(self, root: Optional[Path] = None, env: Optional[EnvMap] = None,
                 path: Optional[Path] = None) -> None:
        if path is not None:
            self.path = Path(path)
        else:
            self.path = configs_dir(root, env) / CONFIG_FILENAME

    # -- io ------------------------------------------------------------------------------------
    def _read(self) -> Dict[str, ConfigEntry]:
        """Load every entry. A corrupt file is quarantined and reported as EMPTY, never raised.

        Three failure levels, three different responses:

        * File missing -> ``{}``. Normal (first run).
        * File unreadable or not JSON or not the expected shape -> quarantine the whole file, log a
          warning, return ``{}``. The user loses a cache, not a session.
        * One entry unparseable (a wrong-typed field) -> skip THAT entry, keep the rest. One bad
          record must not cost the other nineteen."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            LOG.warning("cache: cannot read %s (%s); treating as empty", self.path, exc)
            return {}
        try:
            data = json.loads(text)
        except ValueError as exc:
            LOG.warning("cache: %s is not valid JSON (%s)", self.path, exc)
            _quarantine(self.path, text)
            return {}
        if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
            LOG.warning("cache: %s has an unexpected shape; quarantining", self.path)
            _quarantine(self.path, text)
            return {}
        out: Dict[str, ConfigEntry] = {}
        for key, raw in data["entries"].items():
            try:
                entry = ConfigEntry.from_dict(raw)
            except (FleetError, TypeError, ValueError) as exc:
                LOG.warning("cache: dropping unreadable config entry %s (%s)", key, exc)
                continue
            entry.key = entry.key or str(key)
            out[str(key)] = entry
        return out

    def _write(self, entries: Dict[str, ConfigEntry]) -> None:
        """Atomically replace the store. Entries are key-sorted so the file diffs cleanly."""
        payload = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "entries": {k: replace(entries[k], stale=None).to_dict() for k in sorted(entries)},
        }
        write_json(self.path, payload)

    # -- api -----------------------------------------------------------------------------------
    def put(self, hardware: HardwareProfile, model: Union[str, ModelFile, Path],
            config: InferenceConfig, benchmark: BenchmarkResult, runtime_name: str = "",
            runtime_version: str = "", saved_at: Optional[str] = None) -> ConfigEntry:
        """Record ``config`` (and the benchmark that justified it) as the winner for this triple.

        ``runtime_name`` defaults to ``config.runtime``, which is where it lives in the contract; it
        is accepted separately only so a caller can record a config under the runtime it was
        actually launched with when the two differ."""
        name = (runtime_name or config.runtime or "").strip()
        version = str(runtime_version or "").strip()
        entry = ConfigEntry(
            key=config_cache_key(hardware.fingerprint(), model_key(model), name, version),
            hardware_fingerprint=hardware.fingerprint(),
            model_key=model_key(model),
            runtime_name=name,
            runtime_version=version,
            driver_signature=driver_signature(hardware),
            config=config,
            benchmark=benchmark,
            saved_at=saved_at if saved_at is not None else _utc_now(),
            schema_version=CONFIG_SCHEMA_VERSION,
            stale=None,
        )
        entries = self._read()
        entries[entry.key] = entry
        self._write(entries)
        return entry

    def get(self, hardware: HardwareProfile, model: Union[str, ModelFile, Path],
            runtime_name: str, runtime_version: str = "") -> Optional[ConfigEntry]:
        """Look up the winner for this triple, or ``None``.

        Two-stage lookup, and the second stage is the interesting one:

        1. **Exact key.** If the driver signature moved since the entry was written, the returned
           copy carries ``stale="GPU driver changed ..."``. The config still runs; the numbers
           attached to it were measured against a different driver.
        2. **Same machine, same model, same runtime, DIFFERENT version.** Returned with
           ``stale="runtime version changed X -> Y"``. Without this fallback a llama.cpp upgrade
           would present as a cold cache and silently throw away an autotune the user paid minutes
           for. With it, the caller gets a strong starting point plus an explicit reason to
           re-validate. When several old versions match, the most recently saved one wins (ties
           broken by key, so the answer is deterministic).

        Both reasons can apply at once, in which case both are reported in one string."""
        fingerprint = hardware.fingerprint()
        mkey = model_key(model)
        name = str(runtime_name or "").strip()
        version = str(runtime_version or "").strip()
        entries = self._read()

        exact = entries.get(config_cache_key(fingerprint, mkey, name, version))
        if exact is not None:
            return replace(exact, stale=self._stale_reason(exact, hardware, version))

        lname = name.lower()
        candidates = [e for e in entries.values()
                      if e.hardware_fingerprint == fingerprint
                      and e.model_key == mkey
                      and (e.runtime_name or "").strip().lower() == lname]
        if not candidates:
            return None
        best = sorted(candidates, key=lambda e: (e.saved_at, e.key))[-1]
        return replace(best, stale=self._stale_reason(best, hardware, version))

    @staticmethod
    def _stale_reason(entry: ConfigEntry, hardware: HardwareProfile,
                      runtime_version: str) -> Optional[str]:
        """The user-facing staleness sentence, or ``None`` when the world has not moved.

        Deliberately compares only two things. Everything else that could invalidate a config is
        already in the fingerprint (and so produces a miss, not a stale hit), or is unobservable to
        us — a BIOS power-limit change, a laptop on battery, a thermal-paste job. Those are the
        honest limits of a cache keyed on what we can see, and the reason the benchmark stage is
        expected to re-validate a hit rather than trust it blindly."""
        reasons: List[str] = []
        want = str(runtime_version or "").strip()
        had = str(entry.runtime_version or "").strip()
        if want and had and want != had:
            reasons.append(f"runtime version changed {had} -> {want}")
        elif want != had:
            reasons.append("runtime version is no longer known"
                           if had and not want else "runtime version was not recorded")
        now_driver = driver_signature(hardware)
        if entry.driver_signature and now_driver and entry.driver_signature != now_driver:
            reasons.append("GPU driver changed since this configuration was measured")
        return "; ".join(reasons) if reasons else None

    def entries(self) -> List[ConfigEntry]:
        """Every stored entry, key-sorted. ``stale`` is ``None`` on all of them — staleness is a
        question about a specific lookup, not a property of a record."""
        store = self._read()
        return [store[k] for k in sorted(store)]

    def clear(self) -> None:
        """Delete the store file. For callers clearing a cache, and by tests.

        No ``forgeloop fleet`` subcommand calls this today — ``fleet cache`` reports what is stored
        but does not remove it."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:  # pragma: no cover - permissions
            LOG.warning("cache: could not remove %s (%s)", self.path, exc)


# =============================================================================================
# BenchStore
# =============================================================================================
BENCH_SCHEMA_VERSION = 1
BENCH_FILENAME = "results.jsonl"

#: Below this many matching samples, :meth:`BenchStore.similar` returns ``None`` instead of a
#: number. Three is the smallest count for which a median is not simply one of the two values, and
#: it is a floor, not a target. Stated honestly: at this sample size the p10/p90 returned ARE the
#: observed min and max. They report the spread that was actually seen; they are not tail estimates
#: and no caller may present them as "10% of machines get less than this".
MIN_SIMILAR_SAMPLES = 3

#: VRAM buckets in GiB. Chosen at the boundaries where a model class stops fitting, not on a pretty
#: round grid: 8 GB (a 7B q4 plus context), 12, 16, 24 (a 32B q4), 48. A machine either side of one
#: of these edges runs a different model, so a benchmark from across the edge is not evidence.
_VRAM_EDGES: Sequence[float] = (0.5, 4, 8, 12, 16, 24, 48)
_VRAM_LABELS: Sequence[str] = ("none", "0-4", "4-8", "8-12", "12-16", "16-24", "24-48", "48+")

#: System-RAM buckets in GiB. Wider than the VRAM ladder because RAM affects the CPU/hybrid path
#: through capacity, and capacity effects are step-shaped at powers of two.
_RAM_EDGES: Sequence[float] = (8, 16, 32, 64, 128)
_RAM_LABELS: Sequence[str] = ("0-8", "8-16", "16-32", "32-64", "64-128", "128+")

#: Memory-bandwidth buckets in GB/s, spanning the real hardware population: DDR-only machines,
#: entry GPUs, mid GPUs, and HBM/flagship parts. ``unknown`` is its OWN class and never merges with
#: a numbered one — an unmeasured machine is not evidence about a measured one.
_BW_EDGES: Sequence[float] = (100, 400, 800)
_BW_LABELS: Sequence[str] = ("0-100", "100-400", "400-800", "800+")


def _bucket(value: Optional[float], edges: Sequence[float], labels: Sequence[str]) -> str:
    """Map ``value`` to ``labels[i]`` for the first edge it falls under. ``len(labels) == len(edges)+1``."""
    if value is None:
        return "unknown"
    v = float(value)
    for i, edge in enumerate(edges):
        if v < float(edge):
            return labels[i]
    return labels[-1]


def vram_class(total_vram_bytes: int) -> str:
    """VRAM capacity class (``"none"``, ``"8-12"``, ``"24-48"``, ...). See :data:`_VRAM_EDGES`."""
    return _bucket(float(total_vram_bytes) / GIB, _VRAM_EDGES, _VRAM_LABELS)


def ram_class(total_ram_bytes: int) -> str:
    """System-RAM capacity class. See :data:`_RAM_EDGES`."""
    return _bucket(float(total_ram_bytes) / GIB, _RAM_EDGES, _RAM_LABELS)


def bandwidth_class(gbps: Optional[float]) -> str:
    """Memory-bandwidth class, or ``"unknown"`` when nothing was measured.

    ``unknown`` is deliberately a class of its own rather than a fallback into a numbered bucket. A
    machine whose bandwidth we never measured tells us nothing about one whose bandwidth we did, and
    quietly filing it under "100-400" would let a guess vote in a statistic."""
    return _bucket(gbps, _BW_EDGES, _BW_LABELS)


def _normalize_gpu_name(name: str) -> str:
    """Lowercase and collapse whitespace. No marketing-name aliasing, on purpose.

    "RTX 4090" and "GeForce RTX 4090" stay different strings. Aliasing them would need a hand-kept
    table of vendor naming whims, and the failure mode of a wrong alias (two genuinely different
    parts pooled into one median) is silent and unfalsifiable — exactly the kind of number this repo
    refuses to produce. The cost of NOT aliasing is a smaller sample, which shows up as an honest
    ``None`` from :meth:`BenchStore.similar`."""
    return " ".join(str(name or "").split()).lower()


def similarity_traits(hardware: HardwareProfile) -> Dict[str, str]:
    """The four traits that define "a machine like this one", as a readable dict.

    **The similarity rule, stated in full.** Two machines are similar iff all four match exactly:

    1. **Primary GPU name** (normalized, empty for CPU-only machines). The single strongest
       predictor of decode throughput on the GPU path.
    2. **VRAM class** — because the same GPU name can ship in 8/16 GB variants that run different
       models entirely, and because it carries the whole signal when the name is unavailable (some
       drivers report nothing).
    3. **RAM class** — decides whether the CPU/hybrid path can hold the model at all.
    4. **Bandwidth class** — from the primary GPU's bandwidth when there is a GPU, else from the
       MEASURED system-RAM bandwidth, else ``unknown``. Never a spec-sheet figure: the contract
       (:attr:`~forgeloop.fleet.types.MemoryInfo.effective_bandwidth_gbps`) returns ``None`` rather
       than a theoretical number, and that ``None`` propagates here as its own class.

    Traits 1 and 2 are partly redundant on a well-detected machine. That redundancy is the design:
    detection is best-effort and partial, and the rule has to keep working when half of it is
    missing. The rule is STRICT — it will call two mildly-different machines dissimilar and report
    "not enough data". That is the correct failure direction. A loose rule produces a median over
    machines that share nothing, and a confident median over incomparable data is worse than
    silence."""
    gpu = hardware.primary_gpu
    if gpu is not None:
        bw = gpu.bandwidth_gbps
    else:
        bw = hardware.memory.effective_bandwidth_gbps
    return {
        "gpu_name": _normalize_gpu_name(gpu.name if gpu is not None else ""),
        "vram_class": vram_class(hardware.total_vram_bytes),
        "ram_class": ram_class(hardware.memory.total_bytes),
        "bandwidth_class": bandwidth_class(bw),
    }


def similarity_key(hardware: HardwareProfile) -> str:
    """A 12-char id for the similarity class of a machine — see :func:`similarity_traits`."""
    traits = similarity_traits(hardware)
    return short_hash(*(traits[k] for k in sorted(traits)))


@dataclass
class BenchRecord:
    """One line of the benchmark log: a measured result plus the machine it was measured on.

    The similarity traits are DENORMALIZED into the record (rather than recomputed from a stored
    hardware profile) for two reasons: the file stays greppable by a human debugging a weird
    median, and a future change to the bucket edges cannot silently re-classify history — old lines
    keep the class they were filed under, and the mismatch is visible instead of invisible."""

    hardware_fingerprint: str = ""
    similarity_key: str = ""
    model_key: str = ""
    config_key: str = ""
    runtime_name: str = ""
    runtime_version: str = ""
    gpu_name: str = ""
    vram_class: str = ""
    ram_class: str = ""
    bandwidth_class: str = ""
    result: BenchmarkResult = field(default_factory=BenchmarkResult)
    recorded_at: str = ""
    schema_version: int = BENCH_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchRecord":
        return _lenient_from_dict(cls, data)


@dataclass
class BenchSummary:
    """What machines like this one measured on this model. Every figure is an OBSERVED value.

    Percentiles use the nearest-rank (type-1 inverse-CDF) definition — sort, take index
    ``ceil(q*n)-1`` — so no reported number is an interpolation between two runs that never
    happened. ``samples`` is carried so the caller can qualify the claim, and it is always at least
    :data:`MIN_SIMILAR_SAMPLES`; below that the summary is ``None`` rather than optimistic."""

    samples: int = 0
    similarity_key: str = ""
    model_key: str = ""
    decode_tps_p10: float = 0.0
    decode_tps_median: float = 0.0
    decode_tps_p90: float = 0.0
    load_time_s_median: float = 0.0
    traits: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dc_to_dict(self)


def _nearest_rank(values: Sequence[float], q: float) -> float:
    """The type-1 (inverse-CDF) quantile of ``values`` at ``q`` in [0, 1]: sorted, ``ceil(q*n)-1``.

    Same definition ``forgeloop/training/qae.py`` uses for its group baselines, and for the same
    reason: the result is always a value that was really observed. Assumes a non-empty sequence —
    the only caller has already enforced :data:`MIN_SIMILAR_SAMPLES`."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    idx = math.ceil(q * n) - 1
    return vals[min(max(idx, 0), n - 1)]


class BenchStore:
    """Append-only JSONL log of measured benchmark results.

    Append-only, and one JSON object per line, because of what this file costs to produce. Each line
    is minutes of somebody's afternoon. A rewrite-in-place store loses all of them to one crash mid
    write; an append loses at most the line being written, and a line that lands half-written is
    skipped by the reader while every line before it survives. There is no compaction and no
    deletion API beyond :meth:`clear` — the log is small (a few hundred bytes per result) and its
    value grows with its length.

    Honest limitation: concurrent appends from two processes rely on the OS appending small writes
    atomically, which holds in practice for short lines on local filesystems and is NOT guaranteed
    on a network mount. The reader is written to survive the failure anyway."""

    def __init__(self, root: Optional[Path] = None, env: Optional[EnvMap] = None,
                 path: Optional[Path] = None) -> None:
        if path is not None:
            self.path = Path(path)
        else:
            self.path = benchmarks_dir(root, env) / BENCH_FILENAME

    def append(self, hardware: HardwareProfile, model: Union[str, ModelFile, Path],
               result: BenchmarkResult, runtime_name: str = "", runtime_version: str = "",
               config: Optional[InferenceConfig] = None,
               recorded_at: Optional[str] = None) -> BenchRecord:
        """Append one measured result. Returns the record as written."""
        traits = similarity_traits(hardware)
        record = BenchRecord(
            hardware_fingerprint=hardware.fingerprint(),
            similarity_key=similarity_key(hardware),
            model_key=model_key(model),
            config_key=result.config_key or (config.key() if config is not None else ""),
            runtime_name=str(runtime_name or (config.runtime if config is not None else "")).strip(),
            runtime_version=str(runtime_version or "").strip(),
            gpu_name=traits["gpu_name"],
            vram_class=traits["vram_class"],
            ram_class=traits["ram_class"],
            bandwidth_class=traits["bandwidth_class"],
            result=result,
            recorded_at=recorded_at if recorded_at is not None else _utc_now(),
            schema_version=BENCH_SCHEMA_VERSION,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            # If the previous append died mid-line (a crash between write and flush), the file does
            # not end in a newline. Appending straight onto it would GLUE this record to that
            # fragment, turning one unreadable line into two — losing this result as well as the
            # last one. A leading newline heals the fragment into its own (skipped) line.
            if self._needs_leading_newline():
                fh.write("\n")
            fh.write(line + "\n")
        return record

    def _needs_leading_newline(self) -> bool:
        """True when the log is non-empty and its last byte is not a newline."""
        try:
            if not self.path.exists() or self.path.stat().st_size == 0:
                return False
            with self.path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                return fh.read(1) != b"\n"
        except OSError:  # pragma: no cover - unreadable file; the append will fail loudly anyway
            return False

    def records(self) -> List[BenchRecord]:
        """Every readable record, in file order. Unreadable lines are logged and skipped.

        Skipped rather than raised on: a truncated final line (a Ctrl-C during the append) must cost
        the last result, not the whole history. A missing file is an empty list, not an error."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError as exc:
            LOG.warning("cache: cannot read %s (%s); treating as empty", self.path, exc)
            return []
        out: List[BenchRecord] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(BenchRecord.from_dict(json.loads(line)))
            except (ValueError, FleetError, TypeError) as exc:
                LOG.warning("cache: skipping unreadable %s line %d (%s)", self.path.name, lineno, exc)
        return out

    def similar(self, hardware: HardwareProfile,
                model: Union[str, ModelFile, Path]) -> Optional[BenchSummary]:
        """Median / p10 / p90 decode rate for machines like this one on this model, or ``None``.

        Filters LOCAL records to those whose :func:`similarity_key` matches this machine's, whose
        model key matches, and whose result is both ``ok`` AND ``sane`` with a positive decode rate.
        The ``sane`` requirement is the important one: a run that "succeeded" while emitting
        degenerate whitespace at 300 tok/s is exactly the sample that would poison a median, and the
        contract already gives us a field that says so.

        Returns ``None`` — never a number — when fewer than :data:`MIN_SIMILAR_SAMPLES` samples
        survive. A median over two runs is not a statistic, and the caller printing "machines like
        yours get 41 tok/s" from it would be inventing a benchmark, which this repo does not do."""
        want_key = similarity_key(hardware)
        want_model = model_key(model)
        matched = [r for r in self.records()
                   if r.similarity_key == want_key
                   and r.model_key == want_model
                   and r.result.ok and r.result.sane
                   and float(r.result.decode_tps) > 0.0]
        if len(matched) < MIN_SIMILAR_SAMPLES:
            return None
        decode = [float(r.result.decode_tps) for r in matched]
        loads = [float(r.result.load_time_s) for r in matched]
        return BenchSummary(
            samples=len(matched),
            similarity_key=want_key,
            model_key=want_model,
            decode_tps_p10=_nearest_rank(decode, 0.10),
            decode_tps_median=_nearest_rank(decode, 0.50),
            decode_tps_p90=_nearest_rank(decode, 0.90),
            load_time_s_median=_nearest_rank(loads, 0.50),
            traits=similarity_traits(hardware),
        )

    def clear(self) -> None:
        """Delete the log. For an explicit cache-clearing caller, and for tests.

        Nothing in the CLI calls this today; ``fleet cache`` is read-only."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:  # pragma: no cover - permissions
            LOG.warning("cache: could not remove %s (%s)", self.path, exc)


# =============================================================================================
# Telemetry policy
# =============================================================================================
#: The one opt-in switch. Anything else — including its absence — means no.
TELEMETRY_ENV = "FORGELOOP_TELEMETRY"

#: Values that count as an opt-in. An explicit, closed set: an unrecognised value is NOT consent.
_TELEMETRY_TRUE = frozenset({"1", "true", "yes", "on", "enable", "enabled"})

#: The ONLY :class:`~forgeloop.fleet.types.BenchmarkResult` fields that may appear in a shareable
#: record. An allowlist, because the alternative — scrubbing free text — is a leak with a delay on
#: it. Every entry here is a number, a bool, or a hash. Notably ABSENT: ``error``, whose text comes
#: from the runtime's stderr and, in several llama.cpp failure paths, contains the prompt.
TELEMETRY_RESULT_FIELDS: Tuple[str, ...] = (
    "config_key", "load_time_s", "ttft_s", "prefill_tps", "decode_tps",
    "ram_peak_bytes", "vram_peak_bytes", "ok", "sane", "samples",
)

#: The only :class:`BenchRecord` fields that may appear. ``hardware_fingerprint`` is absent BY
#: DESIGN: it is a stable unique id for one machine, i.e. a tracking cookie. The similarity class
#: carries everything an aggregate needs and identifies a population, not a person.
TELEMETRY_RECORD_FIELDS: Tuple[str, ...] = (
    "similarity_key", "config_key", "runtime_name", "runtime_version",
    "gpu_name", "vram_class", "ram_class", "bandwidth_class", "schema_version",
)


def telemetry_enabled(env: Optional[EnvMap] = None) -> bool:
    """False unless the user explicitly opted in via ``FORGELOOP_TELEMETRY``.

    Default-deny, and the check is against a closed set of affirmative values so that
    ``FORGELOOP_TELEMETRY=no`` and ``FORGELOOP_TELEMETRY=maybe`` are both "no". There is nothing in
    this package that reads this flag and then uploads something — see :func:`redact`."""
    return str(_env(env).get(TELEMETRY_ENV, "")).strip().lower() in _TELEMETRY_TRUE


def redact(result: Union[BenchmarkResult, BenchRecord]) -> Dict[str, Any]:
    """Reduce a result (or a whole record) to the fields that could be shared without leaking.

    **There is no upload code in this module.** Not disabled, not behind a flag, not imported —
    absent. This function exists so the SHAPE of a shareable record is defined, reviewable and
    testable in one place, and so the test suite can assert mechanically that no prompt or response
    text can reach it.

    The mechanism is an allowlist (:data:`TELEMETRY_RESULT_FIELDS`,
    :data:`TELEMETRY_RECORD_FIELDS`). Three things are dropped on purpose and are worth naming:

    * ``error`` — replaced by the boolean ``had_error``. Runtime stderr echoes the prompt in several
      llama.cpp failure paths, and no regex is going to reliably tell a prompt from a stack trace.
    * ``hardware_fingerprint`` — a stable unique machine id. The similarity class is what an
      aggregate actually needs.
    * the raw ``model_key`` — it may be a local path, and local paths contain user names. It is
      replaced by ``model_key_hash``, a deterministic
      :func:`~forgeloop.fleet.util.short_hash`, so the same model still correlates across machines
      without carrying a filesystem path off one.

    The config itself is never included: ``model_path`` is a path, and ``extra`` is an arbitrary
    string map. The already-hashed ``config_key`` identifies it."""
    if isinstance(result, BenchRecord):
        out: Dict[str, Any] = {k: getattr(result, k) for k in TELEMETRY_RECORD_FIELDS}
        out["model_key_hash"] = short_hash(result.model_key)
        out["result"] = redact(result.result)
        return out
    if not isinstance(result, BenchmarkResult):
        raise FleetError(f"cache.redact: expected a BenchmarkResult or BenchRecord, "
                         f"got {type(result).__name__}")
    out = {k: getattr(result, k) for k in TELEMETRY_RESULT_FIELDS}
    out["had_error"] = bool(result.error)
    return out


__all__ = [
    "HOME_ENV", "SUBDIRS", "TELEMETRY_ENV",
    "TELEMETRY_RECORD_FIELDS", "TELEMETRY_RESULT_FIELDS",
    "CONFIG_SCHEMA_VERSION", "CONFIG_FILENAME",
    "BENCH_SCHEMA_VERSION", "BENCH_FILENAME", "MIN_SIMILAR_SAMPLES",
    "BenchRecord", "BenchStore", "BenchSummary", "ConfigEntry", "ConfigStore",
    "bandwidth_class", "benchmarks_dir", "cache_root", "config_cache_key", "configs_dir",
    "driver_signature", "ensure_layout", "find_in_hf_cache", "find_local_model",
    "hf_blob_for", "hf_cache_dir",
    "hf_repo_dir", "hf_repo_dirname", "hf_snapshot_dirs", "logs_dir", "metadata_dir",
    "model_key", "models_dir", "ram_class", "redact", "runtime_dir", "similarity_key",
    "similarity_traits", "subdir", "telemetry_enabled", "vram_class",
]
