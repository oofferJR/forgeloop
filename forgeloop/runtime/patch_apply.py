"""Materialize an agent's proposed file changes into the workspace — safely.

The agent output contract is a map {relative_path: full_new_contents} rather than a unified
diff. This is a deliberate choice: LLMs emit malformed diffs constantly, but they are reliable
at emitting full file bodies. We compute the diff ourselves from git afterwards.

This module is also where the Tier-1 permission boundary lives: every write is checked against
the task's allowed/forbidden paths, and traversal / workspace-escape is rejected.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath


class PathViolation(Exception):
    """Raised when a proposed write would touch a path it is not allowed to."""


def _norm(rel: str) -> PurePosixPath:
    return PurePosixPath(str(rel).replace("\\", "/"))


def _is_under(rel: str, prefixes: list[str]) -> bool:
    p = _norm(rel)
    for pre in prefixes:
        pre_p = _norm(pre)
        pre_str = str(pre_p).rstrip("/")
        if str(p) == pre_str or str(p).startswith(pre_str + "/"):
            return True
    return False


def check_path_allowed(rel: str, allowed: list[str], forbidden: list[str]) -> None:
    norm = _norm(rel)
    parts = norm.parts
    if str(norm).startswith("/") or ".." in parts or (len(parts) and parts[0].endswith(":")):
        raise PathViolation(f"unsafe path (absolute or traversal): {rel}")
    if forbidden and _is_under(rel, forbidden):
        raise PathViolation(f"path is under forbidden_paths: {rel}")
    if allowed and not _is_under(rel, allowed):
        raise PathViolation(f"path is not under allowed_paths {allowed}: {rel}")


def materialize_files(
    workspace: Path,
    files: dict[str, str],
    allowed: list[str],
    forbidden: list[str],
) -> list[str]:
    """Write each {path: contents} into the workspace after safety checks. Returns paths written."""
    workspace = Path(workspace).resolve()
    written: list[str] = []
    for rel, content in files.items():
        check_path_allowed(rel, allowed, forbidden)
        dest = (workspace / rel).resolve()
        # belt-and-suspenders: ensure the resolved path is still inside the workspace
        if workspace not in dest.parents and dest != workspace:
            raise PathViolation(f"path escapes workspace: {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content if isinstance(content, str) else str(content), encoding="utf-8")
        written.append(rel)
    return written
