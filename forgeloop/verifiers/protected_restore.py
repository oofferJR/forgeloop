"""Sealed-test restore — PREVENT test-file tampering by force-restoring protected paths.

**reward = reality**, and reality is "did the patch make the code satisfy the ORIGINAL tests",
not "did the patch quietly rewrite the tests so a broken solution looks green". A whole family of
RLVR reward-hacks (cf. ImpossibleBench, arXiv 2510.20270 — immutable tests) works by editing the
very files that grade the attempt: delete an assertion, weaken a fixture, replace a test body with
``assert True``. If those edits reach the checks, the verifier faithfully certifies a fake pass.

Pick 2 (test-integrity) *detects* such tampering after the fact. This module *prevents* it: BEFORE
the checks run, it byte-restores each protected path to its BASE content (the committed "forgeloop
base", i.e. ``HEAD`` in the throwaway workspace). After the restore the verdict is ALWAYS computed
against the ORIGINAL tests, no matter what the patch wrote — a weakened test simply never exists at
check time. As a side effect it *reports* which protected paths the patch had actually changed, so
the verdict path can flag ``test_tampering`` even though the tamper itself has been neutralized.

Pure stdlib / subprocess / git — ZERO models, ZERO torch. It reuses ``git_ops._git`` (HEAD == the
committed base) and degrades gracefully to a no-op (returns ``[]``) whenever it cannot act safely:
the sandbox is not a LocalSandbox, has no ``.git``, no workspace, or a path is absent. It is
additive and OFF by default (gated by ``VerifierSpec.restore_protected``), so existing runs are
byte-for-byte unchanged when it is off.
"""
from __future__ import annotations

from pathlib import Path

from forgeloop.runtime.git_ops import _git


def _norm(path: str) -> str:
    """Normalize a task-relative path to forward slashes (git's pathspec convention)."""
    return str(path).replace("\\", "/").strip().lstrip("/")


def _workspace_of(sandbox) -> Path | None:
    """Return the sandbox's git workspace if it looks like a LocalSandbox with a real .git.

    We restore via git, so we only act on a workspace that actually has a git repo at its root
    (the throwaway base commit). Anything else — a remote/isolated sandbox with no local git, a
    missing workspace — is handled by degrading to a no-op, never by raising.
    """
    workspace = getattr(sandbox, "workspace", None)
    if workspace is None:
        return None
    workspace = Path(workspace)
    if not workspace.exists() or not (workspace / ".git").exists():
        return None
    return workspace


def _is_tampered(workspace: Path, rel: str) -> bool:
    """True IFF the patch changed this protected path vs the base (HEAD).

    We stage the path first so the comparison also catches a brand-new file written at a protected
    location (an untracked add), then diff the index against HEAD restricted to this pathspec. A
    non-empty name-only diff means the working tree differs from base for this path.
    """
    # Stage this path only (``-A`` scoped to the pathspec) so an untracked overwrite is visible to
    # ``diff --cached``. ``check=False`` — a pathspec that matches nothing is not an error.
    _git(["add", "-A", "--", rel], cwd=workspace, check=False)
    out = _git(["diff", "--cached", "--name-only", "HEAD", "--", rel], cwd=workspace, check=False)
    return bool(out.strip())


def restore_protected(sandbox, paths) -> list[str]:
    """Byte-restore each protected path to its BASE content; report the ones the patch had changed.

    For every path in ``paths`` we (1) detect whether the patch modified it vs the committed base
    (``HEAD``), then (2) hard-restore it with ``git checkout HEAD -- <path>`` so the checks run
    against the ORIGINAL bytes. The return value is the list of paths that were actually tampered
    with (and therefore restored to something different from what the patch left) — the signal the
    verdict path uses to flag ``test_tampering``.

    Degrades to a no-op (returns ``[]``) when it cannot act safely: the sandbox is not a local git
    workspace, ``paths`` is empty, or a given path does not exist in the base. Pure subprocess/git;
    never raises on a bad path (all git calls are best-effort).
    """
    if not paths:
        return []
    workspace = _workspace_of(sandbox)
    if workspace is None:
        return []

    tampered: list[str] = []
    for raw in paths:
        rel = _norm(raw)
        if not rel:
            continue
        # Only restore a path that exists in the base (HEAD). ``cat-file -e HEAD:<rel>`` is a
        # cheap, side-effect-free existence probe; a path absent from base has no original bytes
        # to restore to, so we skip it (graceful degrade — never invent a restore target).
        exists = _git(["cat-file", "-e", f"HEAD:{rel}"], cwd=workspace, check=False)
        probe = _git(["ls-tree", "HEAD", "--", rel], cwd=workspace, check=False)
        if not probe.strip():
            # Not tracked at base — nothing to restore against; skip.
            continue
        _ = exists  # existence already implied by ls-tree; kept as a documented probe

        changed = _is_tampered(workspace, rel)
        # Force the working tree back to base for this path, regardless of what the patch wrote.
        # ``checkout HEAD -- <path>`` overwrites the file with its base blob (best-effort).
        _git(["checkout", "HEAD", "--", rel], cwd=workspace, check=False)
        # Un-stage anything we staged during detection so we leave the index as we found it (the
        # reward path's own ``git add -A`` / diff still sees a clean, base-consistent protected path).
        _git(["reset", "--quiet", "HEAD", "--", rel], cwd=workspace, check=False)
        if changed:
            tampered.append(rel)

    return tampered
