"""Deterministic lexical retrieval over a RepoIndex.

Given a task, rank a repo's files by lexical overlap between the task's issue text /
allowed_paths and each file's path + symbol names. No embeddings, no network, no deps —
just token overlap, fully deterministic so demos and tests are reproducible.
"""
from __future__ import annotations

import re

from forgeloop.memory.repo_index import FileEntry, RepoIndex

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
# Common words that carry no signal for file selection.
_STOP = {
    "the", "a", "an", "is", "it", "to", "of", "on", "in", "for", "and", "or", "not",
    "should", "instead", "do", "not", "be", "with", "that", "this", "if", "else",
    "return", "returns", "raise", "raises", "while", "still", "otherwise", "py", "rs",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t]


def _split_identifier(name: str) -> list[str]:
    """Split snake_case / CamelCase / path-ish identifiers into lowercase word tokens."""
    raw = re.split(r"[_\-./\\:<> ,]+", name)
    out: list[str] = []
    for chunk in raw:
        if not chunk:
            continue
        # CamelCase -> Camel Case
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|[0-9]+", chunk)
        out.extend(p.lower() for p in (parts or [chunk]))
    return out


def _query_tokens(task) -> set[str]:
    toks: list[str] = []
    toks += _tokenize(getattr(task, "issue_text", "") or "")
    for ap in getattr(task, "allowed_paths", []) or []:
        toks += _split_identifier(ap)
    return {t for t in toks if t and t not in _STOP}


def _file_tokens(fe: FileEntry) -> list[str]:
    toks: list[str] = []
    toks += _split_identifier(fe.path)
    for sym in fe.symbols:
        toks += _split_identifier(sym)
    return [t for t in toks if t and t not in _STOP]


def _score(query: set[str], fe: FileEntry, allowed: list[str]) -> tuple[int, int, int]:
    file_toks = _file_tokens(fe)
    file_set = set(file_toks)
    overlap = len(query & file_set)
    # Weight symbol-name hits a little higher: matching a symbol is stronger than a path word.
    sym_set = set()
    for sym in fe.symbols:
        sym_set.update(_split_identifier(sym))
    sym_overlap = len(query & sym_set)
    allowed_bonus = 1 if (allowed and fe.path in allowed) else 0
    return (overlap + sym_overlap + allowed_bonus, overlap, sym_overlap)


def select_relevant(index: RepoIndex, task, k: int = 6) -> list[str]:
    """Return up to `k` file paths from `index`, ranked by lexical relevance to `task`.

    Deterministic: ties break on score components then on path, so the same inputs always
    produce the same ordering.
    """
    query = _query_tokens(task)
    allowed = list(getattr(task, "allowed_paths", []) or [])

    scored: list[tuple[tuple[int, int, int], str]] = []
    for fe in index.files:
        s = _score(query, fe, allowed)
        scored.append((s, fe.path))

    # Sort by score desc, then path asc (deterministic tie-break).
    scored.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]))

    ranked = [path for score, path in scored if score[0] > 0]
    if not ranked:
        # No lexical signal: fall back to allowed_paths, else first files by path.
        if allowed:
            present = {fe.path for fe in index.files}
            ranked = [p for p in allowed if p in present]
        if not ranked:
            ranked = sorted(fe.path for fe in index.files)
    return ranked[:k]
