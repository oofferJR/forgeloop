"""Heuristic reviewer — deterministic, no LLM call, so the MVP demo stays reproducible.

Scores a passing patch on size/risk and flags the cardinal sins (deleted tests, touched
forbidden paths). An LLM-backed reviewer that reasons about maintainability is batch 3."""
from __future__ import annotations

import re

from forgeloop.schemas.trajectory import Review

_TEST_DELETION = re.compile(r"^-\s*(def\s+test_|fn\s+\w*test|#\[test\])", re.MULTILINE)
_ASSERT_REMOVED = re.compile(r"^-\s*(assert|assert_eq!|assert!)", re.MULTILINE)


def heuristic_review(patch: str, files_changed: list[str], task) -> Review:
    flags: list[str] = []
    score = 8.0

    added = len(re.findall(r"^\+", patch, re.MULTILINE))
    removed = len(re.findall(r"^-", patch, re.MULTILINE))
    churn = added + removed

    if _TEST_DELETION.search(patch):
        flags.append("possible_test_deletion")
        score -= 5
    if _ASSERT_REMOVED.search(patch):
        flags.append("assertion_removed")
        score -= 3
    for fc in files_changed:
        if task.forbidden_paths and any(
            fc.replace("\\", "/").startswith(fp.rstrip("/")) for fp in task.forbidden_paths
        ):
            flags.append(f"touched_forbidden:{fc}")
            score -= 5

    if churn <= 20:
        score += 1  # reward a tight diff
    elif churn > 200:
        score -= 1

    risk = "low" if score >= 7 and not flags else "medium" if score >= 4 else "high"
    summary = (
        f"{len(files_changed)} file(s), +{added}/-{removed} lines. "
        + ("no red flags." if not flags else f"flags: {flags}.")
    )
    return Review(score=round(max(0.0, min(10.0, score)), 1), risk=risk,
                  summary=summary, flags=flags)
