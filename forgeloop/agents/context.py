"""Minimal repo navigator: a file tree plus the contents of the files most likely to matter.

This is a deliberately simple stand-in for the future tree-sitter-backed indexer (batch 3).
It reads the workspace the sandbox already prepared."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from forgeloop.runtime.patch_apply import _is_under

_IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules", "target"}
_SOURCE_EXT = {
    ".py", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".js", ".ts",
    ".java", ".rb", ".toml", ".cfg", ".ini", ".md",
}
_MAX_TREE_ENTRIES = 80
_MAX_FILE_BYTES = 8_000
_MAX_TOTAL_BYTES = 24_000


@dataclass
class RepoContext:
    tree: str = ""
    files: dict[str, str] = field(default_factory=dict)


def _rel_posix(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def build_context(sandbox, task) -> RepoContext:
    root = Path(getattr(sandbox, "workspace"))
    all_files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        if any(part in _IGNORE_DIRS for part in p.relative_to(root).parts):
            continue
        all_files.append(p)

    tree_lines = [_rel_posix(p, root) for p in all_files[:_MAX_TREE_ENTRIES]]
    if len(all_files) > _MAX_TREE_ENTRIES:
        tree_lines.append(f"... (+{len(all_files) - _MAX_TREE_ENTRIES} more)")
    tree = "\n".join(tree_lines)

    # Prefer files the agent is allowed to edit; fall back to all source files.
    def relevant(p: Path) -> bool:
        rel = _rel_posix(p, root)
        if task.allowed_paths and not _is_under(rel, task.allowed_paths):
            return False
        return p.suffix in _SOURCE_EXT

    files: dict[str, str] = {}
    budget = _MAX_TOTAL_BYTES
    for p in all_files:
        if budget <= 0:
            break
        if not relevant(p):
            continue
        try:
            body = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if len(body) > _MAX_FILE_BYTES:
            body = body[:_MAX_FILE_BYTES] + "\n...[truncated]..."
        files[_rel_posix(p, root)] = body
        budget -= len(body)

    return RepoContext(tree=tree, files=files)


def build_context_with_memory(sandbox, task, k: int = 6) -> RepoContext:
    """Memory-aware variant of build_context (opt-in; the demos use build_context unchanged).

    Builds a symbol index of the prepared workspace, uses lexical retrieval to choose which
    files to inline, and prepends a compact symbol outline to the tree. Falls back to the plain
    build_context if the memory package is unavailable for any reason.
    """
    try:
        from forgeloop.memory.repo_index import index_repo
        from forgeloop.memory.retrieval import select_relevant
    except ImportError:
        return build_context(sandbox, task)

    root = Path(getattr(sandbox, "workspace"))
    base = build_context(sandbox, task)

    index = index_repo(root)
    chosen = select_relevant(index, task, k=k)

    # Inline the retrieved files (respecting the same per-file/total byte budget as build_context).
    files: dict[str, str] = {}
    budget = _MAX_TOTAL_BYTES
    for rel in chosen:
        if budget <= 0:
            break
        p = root / rel
        if not p.is_file():
            continue
        try:
            body = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if len(body) > _MAX_FILE_BYTES:
            body = body[:_MAX_FILE_BYTES] + "\n...[truncated]..."
        files[rel] = body
        budget -= len(body)
    # If retrieval inlined nothing useful, keep the plain selection so the agent isn't blind.
    if not files:
        files = base.files

    # Prepend a symbol outline for the chosen files.
    outline_lines = ["# symbol outline"]
    for rel in chosen:
        syms = index.symbols_for(rel)
        if syms:
            outline_lines.append(f"{rel}: " + ", ".join(syms[:20]))
        else:
            outline_lines.append(rel)
    outline = "\n".join(outline_lines)

    return RepoContext(tree=outline + "\n\n" + base.tree, files=files)
