"""Content-addressed clone cache for repository sources.

Thesis: reward = reality; the judge is the real verifier. Caching a clone changes
*nothing* about what the verifier sees — the workspace materialized from the cache is
byte-for-byte the same tree at the same commit as one materialized from the source. The
cache is a pure performance affordance: at scale (many tasks over the same repo, as in
SWE-Gym where a single repo hosts dozens of instances), re-cloning from the network on
every ``prepare_workspace`` is wasteful. Instead we keep one local mirror per source and
let git clone from it with ``--local`` — fast, and offline once warmed.

Design invariants:
  - OFF by default. Nothing here runs unless the caller opts in (env FORGELOOP_REPO_CACHE
    truthy, or an explicit ``use_cache=True`` at the call site). With the cache disabled,
    the existing clone path is untouched and existing behavior is byte-for-byte unchanged.
  - Content-addressed. The cache directory for a source is ``cache_root()/<sha1(source)>``,
    so the same URL/path always maps to the same mirror and distinct sources never collide.
  - Never fatal. A cache miss, a stale mirror, or any refresh failure degrades gracefully:
    ``ensure_cached_mirror`` returns ``None`` and the caller falls back to the original
    source. The cache can only make prepares faster, never break them.
  - Pure stdlib. subprocess + hashlib + pathlib only — no heavy imports, so this module (and
    its test) load with zero ML dependencies.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from ..config import PROJECT_ROOT
from . import git_ops

# Environment knobs (all opt-in).
_ENABLE_ENV = "FORGELOOP_REPO_CACHE"
_DIR_ENV = "FORGELOOP_REPO_CACHE_DIR"

_TRUTHY = {"1", "true", "yes", "on"}


def caching_enabled() -> bool:
    """Whether repo caching is turned on via env. DEFAULT False (opt-in only)."""
    return os.environ.get(_ENABLE_ENV, "").strip().lower() in _TRUTHY


def cache_root() -> Path:
    """Directory holding all cached mirrors.

    Defaults to ``PROJECT_ROOT/.cache/repos``; override with env FORGELOOP_REPO_CACHE_DIR.
    The directory is created if missing.
    """
    override = os.environ.get(_DIR_ENV, "").strip()
    root = Path(override) if override else (PROJECT_ROOT / ".cache" / "repos")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _cache_key(source: str) -> str:
    """Stable short hash of the source string; names the per-source mirror directory."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]


def _is_cloneable(source: str) -> tuple[bool, str]:
    """Return (cloneable, clone_src). Mirrors git_ops.prepare_workspace's own test:
    a URL, or a local path that is itself a git repo. clone_src is what git should clone."""
    if git_ops.is_url(source):
        return True, source
    src = Path(source).expanduser().resolve()
    if src.exists() and (src / ".git").exists():
        return True, str(src)
    return False, ""


def _looks_like_sha(base_commit: str) -> bool:
    """Heuristic: a hex string of length >= 7 (and not the literal 'HEAD') looks like a SHA."""
    if not base_commit or base_commit == "HEAD":
        return False
    return len(base_commit) >= 7 and all(c in "0123456789abcdefABCDEF" for c in base_commit)


def _commit_present(cache_dir: Path, sha: str) -> bool:
    """True if <sha> resolves to a commit object inside the cache mirror."""
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=str(cache_dir), capture_output=True, text=True,
    )
    return proc.returncode == 0


def ensure_cached_mirror(
    source: str,
    base_commit: str = "HEAD",
    cache_root_dir: str | Path | None = None,
) -> str | None:
    """Ensure a local clone mirror of ``source`` exists and return its path (or None).

    For a CLONEABLE source (a URL, or a local path that is a git repo) this maintains a
    cached clone at ``<cache_root>/<key>``:
      - if the mirror is absent, ``git clone`` the source there once;
      - if ``base_commit`` looks like a SHA that is NOT present in the mirror, ``git fetch``
        to refresh it (the source moved on since we last cloned);
      - return the mirror path, which git can later clone from with ``--local`` (fast, offline).

    For a NON-cloneable plain directory, return ``None`` — the caller keeps its copytree path.

    NEVER raises on a cache-refresh failure: any subprocess/OS error falls back to ``None`` so
    the caller can proceed from the original source unharmed.
    """
    try:
        cloneable, clone_src = _is_cloneable(source)
        if not cloneable:
            return None

        root = Path(cache_root_dir) if cache_root_dir is not None else cache_root()
        root.mkdir(parents=True, exist_ok=True)
        cache_dir = root / _cache_key(source)

        if not (cache_dir / ".git").exists():
            # Fresh mirror: clone the source once. If it fails, blow away the partial dir.
            if cache_dir.exists():
                _rmtree_quiet(cache_dir)
            proc = subprocess.run(
                ["git", "clone", "--quiet", clone_src, str(cache_dir)],
                cwd=str(root), capture_output=True, text=True,
            )
            if proc.returncode != 0:
                _rmtree_quiet(cache_dir)
                return None
        else:
            # Mirror exists -> decide whether it needs a refresh.
            if _looks_like_sha(base_commit):
                # A pinned SHA is immutable: only fetch if it is missing (the source advanced
                # past our last clone). If it is STILL absent after the fetch, this mirror cannot
                # serve the request -> return None so the caller clones directly from the source.
                if not _commit_present(cache_dir, base_commit):
                    subprocess.run(
                        ["git", "fetch", "--quiet", "--all"],
                        cwd=str(cache_dir), capture_output=True, text=True,
                    )
                    if not _commit_present(cache_dir, base_commit):
                        return None
            else:
                # A non-pinned ref (HEAD / a branch) can MOVE, so a warm mirror may be stale.
                # Refresh, then fast-forward the mirror's checked-out branch to the fetched
                # upstream: `git clone --local` copies the mirror's LOCAL branch, and a bare
                # `git fetch` only updates remote-tracking refs — without the reset the clone
                # would still see the old HEAD. Both steps are best-effort (a failure just leaves
                # the mirror as-is; the clone/checkout downstream still falls back on error).
                subprocess.run(
                    ["git", "fetch", "--quiet", "--all"],
                    cwd=str(cache_dir), capture_output=True, text=True,
                )
                subprocess.run(
                    ["git", "reset", "--hard", "--quiet", "@{upstream}"],
                    cwd=str(cache_dir), capture_output=True, text=True,
                )

        return str(cache_dir)
    except Exception:
        # Cache is a best-effort accelerator; on ANY failure fall back to the source.
        return None


def _rmtree_quiet(path: Path) -> None:
    import shutil

    try:
        shutil.rmtree(path)
    except Exception:
        pass
