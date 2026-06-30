"""RepoNavigatorAgent — picks the files most relevant to the task.

Pure, deterministic retrieval over the memory index (no LLM call). Degrades to [] if the memory
package or the index is unavailable, so it can never break a run."""
from __future__ import annotations

from pathlib import Path


class RepoNavigatorAgent:
    role = "navigator"

    def localize(self, sandbox, task, k: int = 6) -> list[str]:
        try:
            from forgeloop.memory.repo_index import index_repo
            from forgeloop.memory.retrieval import select_relevant
        except ImportError:
            return []
        try:
            index = index_repo(Path(getattr(sandbox, "workspace")))
            return select_relevant(index, task, k=k)
        except Exception:  # noqa: BLE001 — retrieval is best-effort
            return []
