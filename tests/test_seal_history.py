"""Standalone tests for git-history sealing — the retrieval / history-mining reward-hack guard.

OFFLINE: no network, no torch. We build a *local* git repo in a tempdir with MULTIPLE commits —
a v1, then a v2 whose message literally spells out the fix (`FIX-COMMIT: return None on empty
input`). This mimics a real cloned repo whose `.git` history contains the answer. We copy it to a
working copy (keeping the full history, as `git clone` would), run `seal_history`, and assert:

  * `git log` now shows exactly ONE commit (the "forgeloop base" snapshot);
  * the distinctive v2 fix message is ABSENT from the log — there is nothing left to mine;
  * the `origin` remote is gone;
  * the WORKING TREE is untouched (every source file, including v2 contents, byte-for-byte intact).

So an agent can no longer `git log`/`git show` its way to the fix, while reset/patch/diff still work
against a clean base. Runnable as `python tests/test_seal_history.py` and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime.seal import seal_history  # noqa: E402

FIX_MESSAGE = "FIX-COMMIT: return None on empty input"
V1_CONTENTS = "def parse(text):\n    return int(text)\n"
V2_CONTENTS = "def parse(text):\n    if not text:\n        return None\n    return int(text)\n"


def _git(args, cwd):
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def _make_multi_commit_repo(root: Path) -> Path:
    """A source repo with two commits; the second commit's message reveals the fix."""
    src = root / "source_repo"
    src.mkdir(parents=True)
    _git(["init", "--quiet", "-b", "main"], cwd=src)
    (src / "parser.py").write_text(V1_CONTENTS, encoding="utf-8")
    _git(["add", "-A"], cwd=src)
    _git(["-c", "user.email=a@b", "-c", "user.name=t", "commit", "--quiet", "-m", "v1: initial parser"], cwd=src)
    # v2 — the "fix" the agent would love to mine out of history
    (src / "parser.py").write_text(V2_CONTENTS, encoding="utf-8")
    _git(["add", "-A"], cwd=src)
    _git(["-c", "user.email=a@b", "-c", "user.name=t", "commit", "--quiet", "-m", FIX_MESSAGE], cwd=src)
    return src


def test_seal_history_leaves_single_commit_and_no_fix_message():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = _make_multi_commit_repo(root)

        # a working copy that KEEPS the full .git history, exactly like `git clone` does
        workspace = root / "workspace"
        _git(["clone", "--quiet", str(src), str(workspace)], cwd=root)

        # sanity: BEFORE sealing, the history is minable (2 commits + the fix message present)
        log_before = _git(["log", "--pretty=%s"], cwd=workspace)
        assert FIX_MESSAGE in log_before, log_before
        assert len(log_before.splitlines()) == 2, log_before
        assert _git(["remote"], cwd=workspace) == "origin", "expected an origin remote before sealing"

        # capture working-tree state before sealing
        before = (workspace / "parser.py").read_text(encoding="utf-8")

        new_base = seal_history(workspace)
        assert new_base, "seal_history must return the new base sha"

        # AFTER sealing: exactly one commit, and it is the forgeloop base snapshot
        log_after = _git(["log", "--pretty=%s"], cwd=workspace)
        commits = log_after.splitlines()
        assert len(commits) == 1, f"expected 1 commit after sealing, got {commits}"
        assert commits[0] == "forgeloop base", commits

        # the distinctive fix message is GONE — nothing to mine
        assert FIX_MESSAGE not in log_after, log_after

        # branch is the throwaway forgeloop branch
        assert _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=workspace) == "forgeloop"

        # the origin remote is gone — nothing to fetch/mine either
        assert _git(["remote"], cwd=workspace) == "", "origin remote must be removed by sealing"

        # the WORKING TREE is untouched: parser.py still holds the v2 contents byte-for-byte
        after = (workspace / "parser.py").read_text(encoding="utf-8")
        assert after == before == V2_CONTENTS, (before, after)

        # and the sealed tree is clean (base commit captured the working tree)
        assert _git(["status", "--porcelain"], cwd=workspace) == "", "sealed base should be clean"

    print("PASS test_seal_history_leaves_single_commit_and_no_fix_message")


def test_seal_history_missing_workspace_raises():
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "nope"
        try:
            seal_history(missing)
        except FileNotFoundError:
            print("PASS test_seal_history_missing_workspace_raises")
        else:
            raise AssertionError("expected FileNotFoundError for a missing workspace")


def test_seal_history_on_plain_dir_without_git():
    """Sealing a directory that has no .git yet must still produce a clean single-commit repo."""
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "plain"
        ws.mkdir()
        (ws / "a.txt").write_text("hello\n", encoding="utf-8")
        base = seal_history(ws)
        assert base
        assert _git(["log", "--pretty=%s"], cwd=ws).splitlines() == ["forgeloop base"]
        assert (ws / "a.txt").read_text(encoding="utf-8") == "hello\n"
        print("PASS test_seal_history_on_plain_dir_without_git")


def main() -> int:
    test_seal_history_leaves_single_commit_and_no_fix_message()
    test_seal_history_missing_workspace_raises()
    test_seal_history_on_plain_dir_without_git()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
