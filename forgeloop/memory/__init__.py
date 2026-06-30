"""Repo memory: a symbol index, lexical retrieval, and a structured lessons store (Phase 9).

All of this is stdlib-only by default. tree-sitter is used opportunistically if importable,
but the fallbacks (Python `ast`, tolerant regex) keep everything working without extra deps.
"""
from __future__ import annotations

from forgeloop.memory.lessons import Lesson, add_lesson, query
from forgeloop.memory.repo_index import FileEntry, RepoIndex, index_repo
from forgeloop.memory.retrieval import select_relevant

__all__ = [
    "FileEntry",
    "RepoIndex",
    "index_repo",
    "select_relevant",
    "Lesson",
    "add_lesson",
    "query",
]
