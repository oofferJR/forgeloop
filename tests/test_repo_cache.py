"""Standalone tests for the repo-clone cache — OFFLINE, no network, no torch.

Thesis: reward = reality; the judge is the real verifier. The cache must never change what
gets verified — a workspace materialized from a cached mirror is the same tree at the same
commit as one materialized from the source. So these tests prove three things: the cache is
OFF unless opted in; a warmed mirror is reused (not re-cloned); and cloning from the mirror
reproduces the exact source content at the requested commit. We also prove the mirror
self-heals: when the source advances, requesting a newer SHA triggers a fetch so the commit
becomes resolvable; and that a plain (non-git) directory is declined (returns None).

Everything runs against LOCAL git repos created in a temp dir — no remote, no model.

Runnable as `python tests/test_repo_cache.py` (exits non-zero on failure) and
pytest-discoverable."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime import repo_cache  # noqa: E402


# --- local git helpers -------------------------------------------------------

def _git(args, cwd):
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(["init", "--quiet", "-b", "main"], cwd=path)


def _commit_file(repo: Path, name: str, content: str, msg: str) -> str:
    (repo / name).write_text(content, encoding="utf-8")
    _git(["add", "-A"], cwd=repo)
    _git(
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "--quiet", "-m", msg],
        cwd=repo,
    )
    return _git(["rev-parse", "HEAD"], cwd=repo)


# --- tests -------------------------------------------------------------------

def test_caching_off_by_default(monkeypatch):
    """No env -> caching_enabled() is False; FORGELOOP_REPO_CACHE=1 -> True."""
    # Ensure a clean slate regardless of the host environment.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    os.environ.pop("FORGELOOP_REPO_CACHE", None)
    assert repo_cache.caching_enabled() is False

    os.environ["FORGELOOP_REPO_CACHE"] = "1"
    assert repo_cache.caching_enabled() is True
    os.environ["FORGELOOP_REPO_CACHE"] = "true"
    assert repo_cache.caching_enabled() is True
    os.environ["FORGELOOP_REPO_CACHE"] = "0"
    assert repo_cache.caching_enabled() is False
    print("PASS test_caching_off_by_default")


def test_cache_key_stable_and_source_specific():
    a1 = repo_cache._cache_key("file:///repo/a")
    a2 = repo_cache._cache_key("file:///repo/a")
    b = repo_cache._cache_key("file:///repo/b")
    assert a1 == a2 and a1 != b
    print("PASS test_cache_key_stable_and_source_specific")


def test_mirror_created_reused_and_reproduces_content():
    """First call clones the mirror; second returns the SAME path without error; cloning
    --local from the mirror + checkout <sha1> reproduces v1 content exactly."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        _init_repo(src)
        sha1 = _commit_file(src, "file.txt", "v1\n", "v1")

        cache = td / "cache"

        p1 = repo_cache.ensure_cached_mirror(str(src), sha1, cache_root_dir=cache)
        assert p1 is not None, "cloneable local repo must produce a mirror path"
        assert Path(p1).exists() and (Path(p1) / ".git").exists()

        # Reuse: same source -> same path, no error, no re-clone.
        p2 = repo_cache.ensure_cached_mirror(str(src), sha1, cache_root_dir=cache)
        assert p2 == p1

        # Clone --local from the mirror and check out sha1: content must be v1.
        ws = td / "ws"
        _git(["clone", "--quiet", "--local", str(p1), str(ws)], cwd=td)
        _git(["checkout", "--quiet", sha1], cwd=ws)
        assert (ws / "file.txt").read_text(encoding="utf-8") == "v1\n"
        print("PASS test_mirror_created_reused_and_reproduces_content")


def test_mirror_fetches_when_source_advances():
    """Warm the mirror at sha1, add v2 to the SOURCE, then request sha2: the mirror must
    fetch so `git cat-file -e sha2` succeeds inside the cache."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        _init_repo(src)
        sha1 = _commit_file(src, "file.txt", "v1\n", "v1")

        cache = td / "cache"
        mirror = repo_cache.ensure_cached_mirror(str(src), sha1, cache_root_dir=cache)
        assert mirror is not None
        mirror = Path(mirror)

        # sha2 does not exist yet in the mirror.
        sha2 = _commit_file(src, "file.txt", "v2\n", "v2")
        assert not repo_cache._commit_present(mirror, sha2), "sha2 must be absent pre-fetch"

        # Requesting sha2 must trigger a fetch that makes it resolvable.
        again = repo_cache.ensure_cached_mirror(str(src), sha2, cache_root_dir=cache)
        assert again == str(mirror)
        assert repo_cache._commit_present(mirror, sha2), "sha2 must resolve after fetch"
        print("PASS test_mirror_fetches_when_source_advances")


def test_mirror_refreshes_moved_head():
    """A non-pinned ref (HEAD) can MOVE: after the source advances, requesting HEAD again must
    refresh the mirror so a `git clone --local` from it sees the NEW commit, not a stale one."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        _init_repo(src)
        _commit_file(src, "file.txt", "v1\n", "v1")

        cache = td / "cache"
        repo_cache.ensure_cached_mirror(str(src), "HEAD", cache_root_dir=cache)  # warm at v1

        _commit_file(src, "file.txt", "v2\n", "v2")  # source advances

        mirror = repo_cache.ensure_cached_mirror(str(src), "HEAD", cache_root_dir=cache)
        assert mirror is not None
        ws = td / "ws"
        _git(["clone", "--quiet", "--local", str(mirror), str(ws)], cwd=td)
        assert (ws / "file.txt").read_text(encoding="utf-8") == "v2\n", \
            "clone-from-cache must see the refreshed HEAD, not the stale v1"
        print("PASS test_mirror_refreshes_moved_head")


def test_plain_dir_returns_none():
    """A non-git plain directory is not cloneable -> None (caller keeps copytree path)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        plain = td / "plain"
        plain.mkdir()
        (plain / "a.txt").write_text("hi\n", encoding="utf-8")
        cache = td / "cache"
        assert repo_cache.ensure_cached_mirror(str(plain), "HEAD", cache_root_dir=cache) is None
        print("PASS test_plain_dir_returns_none")


def test_missing_source_returns_none():
    """A path that does not exist is not cloneable -> None (never raises)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cache = td / "cache"
        missing = td / "does_not_exist"
        assert repo_cache.ensure_cached_mirror(str(missing), "HEAD", cache_root_dir=cache) is None
        print("PASS test_missing_source_returns_none")


# --- tiny monkeypatch shim so this runs without pytest -----------------------

class _MP:
    """Minimal monkeypatch: records setattr targets and restores them on undo()."""

    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None):
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        for target, name, old in reversed(self._undo):
            setattr(target, name, old)
        self._undo.clear()


def main() -> int:
    test_cache_key_stable_and_source_specific()
    test_mirror_created_reused_and_reproduces_content()
    test_mirror_fetches_when_source_advances()
    test_mirror_refreshes_moved_head()
    test_plain_dir_returns_none()
    test_missing_source_returns_none()

    for fn in (test_caching_off_by_default,):
        mp = _MP()
        try:
            fn(mp)
        finally:
            mp.undo()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
