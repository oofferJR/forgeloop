"""A structured lessons store: accumulated, hard-won knowledge persisted as JSONL.

This is deliberately NOT free-form chat memory. Each Lesson is a typed record with a scope,
the repo it pertains to, the lesson text, supporting evidence, and a confidence. Lessons are
appended to memory/lessons.jsonl (under the project root, gitignored) and queried structurally.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from forgeloop.config import PROJECT_ROOT

DEFAULT_STORE = PROJECT_ROOT / "memory" / "lessons.jsonl"

Scope = Literal["repo", "skill", "failure"]


class Lesson(BaseModel):
    """One structured lesson. `scope` partitions repo facts, transferable skills, and failures."""

    scope: Scope
    repo: str = ""
    lesson: str
    evidence: list[str] = Field(default_factory=list)
    confidence: float = 0.5


def _store_path(path: str | Path | None) -> Path:
    return Path(path) if path is not None else DEFAULT_STORE


def add_lesson(
    scope: Scope,
    lesson: str,
    *,
    repo: str = "",
    evidence: Optional[list[str]] = None,
    confidence: float = 0.5,
    path: str | Path | None = None,
) -> Lesson:
    """Append one structured lesson to the JSONL store and return it."""
    rec = Lesson(
        scope=scope,
        repo=repo,
        lesson=lesson,
        evidence=list(evidence or []),
        confidence=confidence,
    )
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        fh.write(rec.model_dump_json() + "\n")
    return rec


def query(
    scope: Optional[Scope] = None,
    repo: Optional[str] = None,
    contains: Optional[str] = None,
    *,
    path: str | Path | None = None,
) -> list[Lesson]:
    """Return lessons matching all provided filters. Missing store => []."""
    store = _store_path(path)
    if not store.exists():
        return []
    needle = contains.lower() if contains else None
    out: list[Lesson] = []
    for line in store.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = Lesson.model_validate_json(line)
        except (ValueError, json.JSONDecodeError):
            continue  # tolerate a corrupt line rather than blowing up the whole query
        if scope is not None and rec.scope != scope:
            continue
        if repo is not None and rec.repo != repo:
            continue
        if needle is not None and needle not in rec.lesson.lower():
            continue
        out.append(rec)
    return out
