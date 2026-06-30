"""Ingestion: build `Task`s from real-world sources (SWE-bench instances, GitHub issues)."""
from __future__ import annotations

from forgeloop.ingest.swebench import (
    load_swebench_file,
    task_from_swebench_instance,
)
from forgeloop.ingest.github import task_from_github_issue

__all__ = [
    "task_from_swebench_instance",
    "load_swebench_file",
    "task_from_github_issue",
]
