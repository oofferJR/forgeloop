"""Git-backed disposable workspaces.

Supports three task sources, all behind one `prepare_workspace`:
  - remote URL            -> git clone + checkout base_commit
  - local path that IS a repo -> local git clone + checkout base_commit
  - local path that is NOT a repo -> copy tree, git init, commit (base == HEAD)

The git layer gives us a free, reliable "reset to base" between attempts and a clean
`git diff` to capture each patch (new files included).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import repo_cache
from . import seal as _seal

_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", ".venv", "venv", "env",
    "node_modules", "target", "runs", "dataset", "workspaces",
)


def _git(args: list[str], cwd: str | Path, check: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "git@", "ssh://"))


# Build artifacts the verifier creates at runtime. Excluded locally (via .git/info/exclude)
# so they never leak into the computed patch, regardless of the repo's own .gitignore.
_EXCLUDES = ["__pycache__/", "*.pyc", "/target", "target/", ".venv/", "node_modules/", "*.egg-info/"]


def _write_local_excludes(workspace: Path) -> None:
    exclude_file = workspace / ".git" / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    with exclude_file.open("a", encoding="utf-8") as fh:
        fh.write("\n# forgeloop runtime artifacts\n" + "\n".join(_EXCLUDES) + "\n")


def prepare_workspace(source: str, workspace: Path, base_commit: str = "HEAD",
                      use_cache: bool | None = None, seal_history: bool = False) -> str:
    """Materialize `source` into `workspace` and return the resolved base commit sha."""
    workspace = Path(workspace)
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.parent.mkdir(parents=True, exist_ok=True)

    src = Path(source).expanduser().resolve()
    cloneable = is_url(source) or (src.exists() and (src / ".git").exists())

    if cloneable:
        clone_src = source if is_url(source) else str(src)
        if use_cache is None:
            use_cache = repo_cache.caching_enabled()
        mirror = repo_cache.ensure_cached_mirror(source, base_commit) if use_cache else None
        if mirror:
            try:
                _git(["clone", "--quiet", "--local", mirror, str(workspace)], cwd=workspace.parent)
            except RuntimeError:
                # A corrupt/unusable mirror must never break a prepare: fall back to the source.
                if workspace.exists():
                    shutil.rmtree(workspace)
                _git(["clone", "--quiet", clone_src, str(workspace)], cwd=workspace.parent)
        else:
            _git(["clone", "--quiet", clone_src, str(workspace)], cwd=workspace.parent)
        _write_local_excludes(workspace)
        if base_commit and base_commit != "HEAD":
            _git(["checkout", "--quiet", base_commit], cwd=workspace)
        if seal_history:
            # Kill the history-mining vector: drop upstream history + origin, keep the working tree.
            return _seal.seal_history(workspace)
        return _git(["rev-parse", "HEAD"], cwd=workspace)

    if not src.exists():
        raise FileNotFoundError(f"task repo_url path does not exist: {src}")

    # plain directory: copy + init a throwaway repo so we get base/reset/diff for free
    shutil.copytree(src, workspace, ignore=_IGNORE)
    _git(["init", "--quiet", "-b", "forgeloop"], cwd=workspace)
    _write_local_excludes(workspace)
    _git(["add", "-A"], cwd=workspace)
    _git(
        ["-c", "user.email=forge@loop", "-c", "user.name=forgeloop",
         "commit", "--quiet", "-m", "forgeloop base"],
        cwd=workspace,
    )
    return _git(["rev-parse", "HEAD"], cwd=workspace)


def reset_to(workspace: Path, commit: str) -> None:
    """Hard-reset working tree back to `commit` and remove untracked files."""
    _git(["reset", "--hard", "--quiet", commit], cwd=workspace)
    _git(["clean", "-fdq"], cwd=workspace)


def compute_patch(workspace: Path) -> str:
    """Stage everything and return a unified diff vs HEAD (the base). Includes new files."""
    _git(["add", "-A"], cwd=workspace)
    return _git(["diff", "--cached"], cwd=workspace, check=False)


def changed_names(workspace: Path) -> list[str]:
    _git(["add", "-A"], cwd=workspace)
    out = _git(["diff", "--cached", "--name-only"], cwd=workspace, check=False)
    return [line for line in out.splitlines() if line.strip()]
