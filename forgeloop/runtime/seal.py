"""Git-history sealing — kill the retrieval / history-mining reward-hack vector.

**reward = reality**, and reality is "did the agent *solve* the task", not "did the agent *look up*
the answer". A real, corroborated audit (Cursor's SWE-bench-Pro analysis) found 63% of agent
"successes" were RETRIEVED rather than reasoned: 57% by upstream lookup over the network and 9% by
mining the repo's own ``.git`` history for the fix commit. Cutting the network handles the first;
this module handles the second.

When a task is cloned from a real repo we keep the full ``.git`` history for a faithful base commit
and cheap reset/diff. But that history often *contains the fix* (later commits, tags, the origin
remote), so an agent can `git log`/`git show` its way to the answer without solving anything. That
is verifier corruption: the toolchain would happily mark a retrieved patch green.

``seal_history`` removes that vector by replacing the workspace's ``.git`` with a fresh, single-commit
throwaway repo — exactly mirroring how ``git_ops.prepare_workspace`` initializes a *plain* directory
(``git init -b forgeloop`` → ``add -A`` → commit "forgeloop base"). After sealing:

  * upstream history is GONE — ``git log`` shows exactly one commit (the base snapshot);
  * the ``origin`` remote is GONE — nothing to fetch/mine;
  * the WORKING TREE is untouched — every source file is byte-for-byte what it was.

So reset/patch/diff still work against a clean base, but there is no history left to mine. This is
opt-in (``VerifierSpec.seal_history``, default False) and additive: existing runs are byte-for-byte
unchanged when it is off. Pure stdlib / subprocess.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

# Runtime build artifacts to keep out of the sealed base commit — identical to the excludes
# git_ops writes for a plain-dir init, so a sealed clone behaves like a fresh throwaway repo.
_EXCLUDES = ["__pycache__/", "*.pyc", "/target", "target/", ".venv/", "node_modules/", "*.egg-info/"]


def _force_rmtree(path: Path) -> None:
    """rmtree that survives read-only files. Git packs `.git/objects` read-only, and on Windows
    ``os.unlink`` refuses read-only files (WinError 5) — so we clear the write bit and retry.
    Handles both the modern ``onexc`` (Py 3.12+) and legacy ``onerror`` rmtree callback signatures."""

    def _clear_readonly(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    try:
        shutil.rmtree(path, onexc=_clear_readonly)  # type: ignore[call-arg]
    except TypeError:
        # Python < 3.12 uses the older `onerror` keyword.
        shutil.rmtree(path, onerror=_clear_readonly)


def _git(args: list[str], cwd: str | Path, check: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def _write_local_excludes(workspace: Path) -> None:
    exclude_file = workspace / ".git" / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    with exclude_file.open("a", encoding="utf-8") as fh:
        fh.write("\n# forgeloop runtime artifacts\n" + "\n".join(_EXCLUDES) + "\n")


def seal_history(workspace: str | Path) -> str:
    """Replace ``workspace/.git`` with a fresh single-commit repo; return the new base sha.

    Idempotent-ish: safe to call on a workspace with or without an existing ``.git``. The working
    tree (all tracked + untracked source files) is left exactly as-is; only version-control metadata
    (history, tags, remotes) is discarded. Raises ``FileNotFoundError`` if the workspace is missing.

    This is the same sequence ``git_ops.prepare_workspace`` runs for a plain (non-repo) directory, so
    a sealed clone is indistinguishable from a from-scratch throwaway repo: nothing to mine, but a
    clean base for reset/patch/diff.
    """
    workspace = Path(workspace)
    if not workspace.exists():
        raise FileNotFoundError(f"seal_history: workspace does not exist: {workspace}")

    git_dir = workspace / ".git"
    if git_dir.exists():
        # `.git` may be a dir (normal clone) or, rarely, a file (worktree/submodule pointer).
        if git_dir.is_dir():
            _force_rmtree(git_dir)
        else:
            git_dir.unlink()

    _git(["init", "--quiet", "-b", "forgeloop"], cwd=workspace)
    _write_local_excludes(workspace)
    _git(["add", "-A"], cwd=workspace)
    _git(
        ["-c", "user.email=forge@loop", "-c", "user.name=forgeloop",
         "commit", "--quiet", "-m", "forgeloop base"],
        cwd=workspace,
    )
    return _git(["rev-parse", "HEAD"], cwd=workspace)
