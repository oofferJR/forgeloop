"""Content-addressed verify cache — memoize a REAL verdict, keyed on everything that determines it.

**reward = reality, and the cache never changes that.** The re-execution-heavy paths (best-of-N,
bench, the verify-verifier mutation gauntlet) re-run the *real* verifier on byte-identical (files,
checks, base) inputs over and over. This module lets those OPT-IN paths serve an identical execution
from a memo of its PRIOR REAL verdict instead of re-running it. It is:

  * PURE stdlib (``hashlib`` + ``json`` only). No torch, no transformers, no numpy, no network — a
    subprocess purity test (tests/test_verify_cache.py) asserts torch/numpy never land in
    ``sys.modules`` on import, mirroring tests/test_reward_dense.py.
  * NEVER a model. A cache hit replays a real ``(passed, per_check)`` verdict that the real toolchain
    already produced for a byte-identical execution. It is a memoized real run, not an opinion, not an
    approximation. There is no LLM-as-judge anywhere in this file.
  * OFF by default. ``cached_verify(task, files, run_real, cache=None)`` with ``cache=None`` ALWAYS
    calls ``run_real()`` and is byte-identical to not having this module at all. Only an explicit
    caller (audit / bench / selection) may pass a live cache. It is NEVER wired into the GRPO training
    reward — ``train_grpo`` must always re-execute fresh so the RL signal is a live real verdict.

THESIS-CRITICAL — KEY COMPLETENESS IS THE WHOLE GAME. A memoized verdict is a pure function of the
cache key ONLY IF the key includes EVERYTHING that determines the real verdict. Miss one input and the
cache would serve a *stale* verdict for an execution that is not actually identical — a correctness
bug that silently corrupts the reward signal. So :func:`verdict_key` enumerates the verdict-determining
inputs exhaustively and documents WHY omitting each would be unsound. When in doubt, a new input that
can change the real verdict MUST be added to the key (and the default stays OFF).

Scope note: the key covers the inputs to ``command_verifier.run_verifier(sandbox, task)`` — the real
(checks, passed) contract these audit/bench/selection paths re-execute. ``score_completion`` layers a
few OFF-by-default post-verdict gates on top (``test_integrity``, ``coverage_gate``/``coverage_cmd``);
those are folded into the key too (cheap, and future-proof) so a task that toggles one can never share
a memo with a task that did not. See :data:`KEY_COMPONENTS` for the exhaustive list.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional

# --------------------------------------------------------------------------------------------
# What goes into the key, and WHY leaving it out would be unsound. This is documentation the
# reader can audit; the code below builds the key from exactly these inputs.
# --------------------------------------------------------------------------------------------
KEY_COMPONENTS: dict[str, str] = {
    "setup":              "verifier.setup commands run before checks; a different setup can change "
                          "the tree the checks grade, so a different setup => a different verdict.",
    "checks":             "verifier.checks ARE the graded commands; changing one changes pass/fail.",
    "hidden_checks":      "held-out checks also sink the verdict (overfit guard); omit => a hidden "
                          "failure would be memoized as a pass.",
    "language":           "selects the failure classifier and (downstream) toolchain semantics; a "
                          "verdict computed for one language must not be replayed for another.",
    "base_commit":        "the base tree the patch is applied ON TOP of; a different base => "
                          "different surrounding code => a check can flip. Omit => stale verdict.",
    "seal_history":       "sealing rewrites .git to a single commit before checks; a check that "
                          "mines history/origin behaves differently sealed vs not => affects verdict.",
    "restore_protected":  "when set, protected paths are byte-restored to base BEFORE checks and any "
                          "tamper is surfaced as a FAILING check — it changes the graded tree AND can "
                          "flip the verdict, so it must be in the key.",
    "protected_paths":    "WHICH paths get restored/tamper-checked; different sets => different graded "
                          "tree => different verdict.",
    "test_integrity":     "score_completion's AST test-integrity gate can force a FAIL; toggling it "
                          "changes the verdict for the same files, so a memo must not cross the flag.",
    "coverage_gate":      "the patch-coverage gate can withhold all_pass; same reasoning as above.",
    "coverage_cmd":       "the dedicated coverage command the gate runs; changing it changes what the "
                          "gate measures and thus whether it withholds.",
    "timeout_seconds":    "limits.timeout_seconds is passed to sandbox.run for every setup+check "
                          "(command_verifier.run_verifier), so a SLOWER check that finishes under a "
                          "large timeout but is killed (-> a 'timed out' FAIL) under a small one flips "
                          "the verdict. Omit => a disk-persisted memo keyed only on content could serve "
                          "a stale verdict across two tasks that differ ONLY in timeout. Read via "
                          "getattr(task.limits, ...) with a stable default so absence never raises.",
    "deterministic_env":  "Upgrade-1's deterministic execution env (flag + extra vars). A different "
                          "PYTHONHASHSEED/SOURCE_DATE_EPOCH/etc. is a different execution that can "
                          "change the verdict; omit => two genuinely different runs collide. Read via "
                          "getattr with safe defaults so this file is correct BEFORE and AFTER "
                          "Upgrade-1 lands (absent => contributes a stable 'off' marker).",
    "files":              "the materialized file bytes ARE the code under test — the single biggest "
                          "determinant of the verdict. Hashed per-path (sorted path -> sha256(bytes)) "
                          "so byte-identical file maps collide and any one-byte change does not.",
}

# Bump if the SERIALIZATION FORMAT below changes in a way that would make an old on-disk memo
# mean something different for the same real inputs (defensive: a format change must not silently
# reuse memos written under the old layout). Purely internal to the key string.
_KEY_SCHEMA = "verify_cache/v1"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_text(s: str) -> str:
    return _sha256_bytes(s.encode("utf-8"))


def _file_digest(content) -> str:
    """sha256 of one file's materialized bytes.

    Mirrors how materialize_files writes them: ``str`` content is UTF-8 encoded; anything else is
    coerced with ``str()`` first (patch_apply does exactly ``content if isinstance(content, str)
    else str(content)``), so the digest matches the bytes that actually hit disk.
    """
    if isinstance(content, bytes):
        return _sha256_bytes(content)
    text = content if isinstance(content, str) else str(content)
    return _sha256_text(text)


def _deterministic_env_repr(verifier) -> list:
    """A stable, sorted representation of Upgrade-1's deterministic-env inputs.

    Read defensively with ``getattr`` so this is correct both BEFORE Upgrade-1 (the attributes do
    not exist yet => a stable ``[False, []]`` "off" marker, i.e. the key is unaffected today) and
    AFTER it lands (the flag + any extra env vars, sorted so dict/set ordering can never perturb the
    key). ``deterministic_env_extra`` is treated as a mapping of ``name -> value`` overrides; we sort
    its items and stringify so the representation is JSON-stable and process-independent.
    """
    flag = bool(getattr(verifier, "deterministic_env", False))
    extra = getattr(verifier, "deterministic_env_extra", None) or {}
    try:
        items = sorted((str(k), str(v)) for k, v in dict(extra).items())
    except (TypeError, ValueError, AttributeError):
        # Anything non-mapping-shaped => contribute nothing extra but keep the flag; never raise.
        items = []
    return [flag, items]


def verdict_key(task, files: dict) -> str:
    """Return a sha256 hex digest over EVERYTHING that determines the real verdict for ``files``.

    The digest is a pure function of a canonical, SORTED JSON serialization of the verdict-determining
    inputs enumerated in :data:`KEY_COMPONENTS`. It is deterministic and STABLE across processes and
    machines: no ``set``/``dict`` iteration order leaks in (every collection is sorted), no wall-clock
    or ``id()`` or PYTHONHASHSEED dependence, and the file bytes enter only through their sha256 (so a
    huge file map still yields a short, comparable key).

    Completeness is the whole point (see the module docstring): every field below can flip the real
    verdict, so each must be in the key. If it is not in the key, a byte-identical *key* could map to
    a DIFFERENT real verdict, and a hit would replay a stale one — a correctness bug. Adding a field
    here can only ever cause more cache MISSES (extra real runs), never a wrong hit, so err toward
    inclusion for anything that touches the verdict.
    """
    v = task.verifier

    # File bytes: sorted (path -> sha256(bytes)). Sorting kills dict-order dependence; hashing the
    # bytes (not embedding them) keeps the key small and comparable. Paths are normalized to forward
    # slashes so a Windows-authored map and a POSIX one collide iff they truly write the same files.
    file_digests = sorted(
        (str(path).replace("\\", "/"), _file_digest(content))
        for path, content in (files or {}).items()
    )

    # limits.timeout_seconds is verdict-determining (run_verifier passes it to every sandbox.run, so a
    # too-small timeout can turn a slow-but-correct check into a 'timed out' FAIL). Read it defensively
    # so a task-like object without a `.limits` still keys (contributing the stable default) and never
    # raises; coerce to int so 120 and 120.0 collide.
    _limits = getattr(task, "limits", None)
    try:
        _timeout_seconds = int(getattr(_limits, "timeout_seconds", 0) or 0)
    except (TypeError, ValueError):
        _timeout_seconds = 0

    payload = {
        "schema": _KEY_SCHEMA,
        # --- verifier command surface (sorted: order of independent commands must not matter for
        #     the *identity* of the execution; the same set of commands is the same graded work) ---
        "setup": sorted(str(c) for c in v.setup),
        "checks": sorted(str(c) for c in v.checks),
        "hidden_checks": sorted(str(c) for c in v.hidden_checks),
        # --- environment / tree-shaping inputs ---
        "language": str(task.language),
        "base_commit": str(task.base_commit),
        "seal_history": bool(v.seal_history),
        "restore_protected": bool(getattr(v, "restore_protected", False)),
        "protected_paths": sorted(str(p) for p in getattr(v, "protected_paths", []) or []),
        # --- score_completion post-verdict gates (folded in so a memo never crosses a flag flip) ---
        "test_integrity": bool(getattr(v, "test_integrity", False)),
        "coverage_gate": bool(getattr(v, "coverage_gate", False)),
        "coverage_cmd": ("" if getattr(v, "coverage_cmd", None) is None
                         else str(getattr(v, "coverage_cmd"))),
        # --- execution budget: a too-small timeout can flip a slow check to a 'timed out' FAIL ---
        "timeout_seconds": _timeout_seconds,
        # --- Upgrade-1 deterministic env (safe getattr; stable 'off' marker until it lands) ---
        "deterministic_env": _deterministic_env_repr(v),
        # --- the code under test ---
        "files": file_digests,
    }

    # sort_keys + fixed separators => a single canonical string for identical inputs on any process.
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _sha256_text(canonical)


def normalize_verdict(passed: bool, per_check, total: float = 0.0) -> dict:
    """Coerce a real verdict into the small, json-able memo shape stored in the cache.

    ``per_check`` is the shared selection contract: a list of ``(command, passed)`` for every
    non-setup check that ran (visible + hidden), exactly as ``RewardResult.per_check`` and
    ``run_verifier`` expose it. We store ONLY ``{passed, per_check, total}`` — never full
    stdout/stderr, never a model, never anything but the real outcome the toolchain produced. Lists
    (not tuples) so a JSON round-trip through on-disk persistence is identity-stable.

    ``total`` is the REAL scalar reward the miss path computed (``RewardResult.total``). Storing it
    lets a HIT replay the exact same total the real run produced, instead of a lossy reconstruction
    from ``passed`` alone (a reconstruction drops per-check partial credit, minimal_diff,
    test_deletion and the dense term, so a hit would rank differently from its own miss — a
    ranking-correctness bug). It defaults to ``0.0`` so the two-arg callers that only ever consume
    ``passed``/``per_check`` (e.g. the mutation gate, whose kill verdict is a pure function of
    ``passed``) keep working unchanged. **reward = reality:** ``total`` is the real run's own number,
    never an estimate.
    """
    norm_pc = [[str(cmd), bool(ok)] for cmd, ok in (per_check or [])]
    return {"passed": bool(passed), "per_check": norm_pc, "total": float(total)}


class VerifyCache:
    """In-memory (optionally disk-backed) memo of REAL verdicts keyed by :func:`verdict_key`.

    A stored value is the small json-able dict from :func:`normalize_verdict` — ``{passed: bool,
    per_check: [[cmd, passed], ...], total: float}`` — NOT a model and NOT full output. ``get``/``put`` are the
    whole surface; ``hits``/``misses`` feed :meth:`stats`. On-disk JSON persistence is OPTIONAL and
    BEST-EFFORT: ``load``/``save`` never raise (a corrupt or unwritable cache file must never break
    a real run), because the cache is an accelerator, never a source of truth.
    """

    def __init__(self, persist_dir: Optional[str] = None, filename: str = "verify_cache.json"):
        self._store: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        self._persist_dir = Path(persist_dir) if persist_dir else None
        self._filename = filename
        if self._persist_dir is not None:
            self.load()

    # -- core memo surface ------------------------------------------------------------------
    def get(self, key: str) -> Optional[dict]:
        """Return the stored verdict for ``key`` (and count a hit), or ``None`` (and count a miss)."""
        v = self._store.get(key)
        if v is None:
            self.misses += 1
            return None
        self.hits += 1
        return v

    def put(self, key: str, verdict: dict) -> None:
        """Store a REAL ``verdict`` (a ``{passed, per_check, total}`` dict) under ``key``.

        Best-effort persistence: if a persist dir is configured, the store is flushed to disk after
        the write. A persistence failure is swallowed (the in-memory memo still stands).
        """
        self._store[key] = verdict
        if self._persist_dir is not None:
            self.save()

    def __contains__(self, key: str) -> bool:
        # Membership probe that does NOT perturb hit/miss stats (get() is the counting accessor).
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "lookups": total,
            "hit_rate": (self.hits / total) if total else 0.0,
        }

    # -- best-effort on-disk persistence ----------------------------------------------------
    def _path(self) -> Optional[Path]:
        if self._persist_dir is None:
            return None
        return self._persist_dir / self._filename

    def load(self) -> None:
        """Merge any on-disk memo into the in-memory store. Best-effort — never raises.

        Only well-formed ``{passed, per_check}`` entries are accepted; a corrupt file, a missing
        file, or a malformed entry is ignored (the cache simply starts colder). This keeps the cache
        from ever becoming a way to inject a fake verdict from disk: anything that is not shaped like
        a real memo is dropped.
        """
        path = self._path()
        if path is None:
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        entries = raw.get("entries", raw)  # tolerate either {"entries": {...}} or a bare map
        if not isinstance(entries, dict):
            return
        for key, verdict in entries.items():
            if not isinstance(key, str) or not isinstance(verdict, dict):
                continue
            if "passed" not in verdict or "per_check" not in verdict:
                continue
            pc = verdict.get("per_check")
            if not isinstance(pc, list):
                continue
            # ``total`` is tolerated-if-missing for backward compat: a memo written by an older
            # build (before ``total`` was stored) still loads, defaulting to 0.0. A non-numeric or
            # absent value degrades to 0.0 rather than dropping the whole entry.
            try:
                total = float(verdict.get("total", 0.0))
            except (TypeError, ValueError):
                total = 0.0
            self._store[key] = {
                "passed": bool(verdict["passed"]),
                "per_check": [[str(c[0]), bool(c[1])]
                              for c in pc if isinstance(c, (list, tuple)) and len(c) == 2],
                "total": total,
            }

    def save(self) -> None:
        """Flush the in-memory store to disk as JSON. Best-effort — never raises."""
        path = self._path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"schema": _KEY_SCHEMA, "entries": self._store}
            path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
                encoding="utf-8",
            )
        except OSError:
            return


def cached_verify(task, files: dict, run_real: Callable[[], dict],
                  cache: Optional[VerifyCache] = None) -> tuple[dict, bool]:
    """Serve a REAL verdict for ``(task, files)`` from ``cache`` if present, else run it for real.

    ``run_real`` is a caller-supplied thunk that performs the ACTUAL real execution and returns a
    ``{passed, per_check}`` verdict dict (the caller wraps whatever produces the real verdict —
    ``run_verifier`` or ``score_completion`` — and normalizes it, e.g. via :func:`normalize_verdict`).

    Contract:
      * ``cache is None`` (the DEFAULT everywhere): ALWAYS calls ``run_real()`` and returns
        ``(verdict, False)``. Byte-identical to not having this module — no key is computed, no memo
        is consulted. This is what keeps the feature OFF by default and the training reward pristine.
      * ``cache`` given and the key is present: returns the STORED real verdict + ``True`` WITHOUT
        calling ``run_real`` (a memoized real run replayed for a byte-identical execution).
      * ``cache`` given and the key is absent: calls ``run_real()``, stores the result under the key,
        and returns ``(verdict, False)``.

    The returned bool is ``was_hit`` (True iff served from cache). A hit NEVER re-executes; a miss
    ALWAYS executes for real, so the only thing the cache can ever do is skip a byte-identical re-run.
    """
    if cache is None:
        return run_real(), False
    key = verdict_key(task, files)
    hit = cache.get(key)
    if hit is not None:
        return hit, True
    verdict = run_real()
    cache.put(key, verdict)
    return verdict, False
