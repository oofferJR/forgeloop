"""Dataset dedup + quality filtering — clean the harvest before it becomes training data.

**reward = reality; the judge is the real verifier.** That thesis has a corollary the RL
literature keeps rediscovering: a verifier-grounded loop is only as honest as the data it
learns from. Two failure modes poison a harvest even when every row "passed" the judge:

  1. **Duplication.** The same task solved the same way N times inflates its weight in the
     gradient. The model over-fits a handful of prompts instead of generalizing. Identical
     examples are noise dressed up as signal.

  2. **Reward hacking that slipped through.** A patch that deletes or weakens a test can make
     the checks "pass" for the wrong reason. The reward function already punishes this
     (see forgeloop.training.reward._TEST_DELETION), but a row can still land in the harvest
     when the deletion didn't flip the verdict. Training on it teaches the policy the exact
     behavior we most want to avoid: cheating the verifier instead of satisfying it.

This module is the quality gate that runs on the RAW harvested rows (which still carry the
`patch` and `task_id` fields) BEFORE format.py reshapes them into chat/preference examples.
Every filter is a pure function returning `(kept, dropped)` so the caller can log exactly what
was removed and why — no silent data loss.

Design constraints (deliberate):
  - **Pure standard library.** No torch/transformers/datasets. This gate must load and run in
    a bare orchestration environment, so a data-cleaning pass never drags in ML deps.
  - **Off by default.** `apply_sft_filters` / `apply_dpo_filters` with all flags at their
    defaults return the rows unchanged (order-preserving, same objects). Existing behavior is
    byte-for-byte identical until a caller opts in.
  - **Single-sourced "reward hacking".** The test-deletion pattern is imported from
    forgeloop.training.reward so the definition of a reward-hacking patch lives in exactly one
    place: the reward function that scores it during RL and the filter that drops it before SFT
    agree by construction.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

# Single source of truth for "this patch deleted/weakened a test" — the same compiled regex the
# verifier-grounded reward uses to punish reward hacking during RL. Importing reward is cheap:
# it pulls in no torch/transformers (it only orchestrates the sandbox/verifier lazily).
from forgeloop.training.reward import _TEST_DELETION

Row = dict[str, Any]


def dedup_rows(rows: list[Row], key_fn: Callable[[Row], Any]) -> tuple[list[Row], list[Row]]:
    """Drop later rows whose ``key_fn(row)`` was already seen; keep the first occurrence.

    Order-preserving and stable: the returned ``kept`` list is exactly the input with duplicate
    keys removed, in original order. ``dropped`` holds the removed rows in the order they were
    encountered. A duplicate is decided purely by the caller's key — identity of the dict object
    is irrelevant, so two distinct dicts with the same key collapse to one.
    """
    kept: list[Row] = []
    dropped: list[Row] = []
    seen: set = set()
    for row in rows:
        key = key_fn(row)
        if key in seen:
            dropped.append(row)
            continue
        seen.add(key)
        kept.append(row)
    return kept, dropped


def drop_reward_hacks(rows: list[Row], patch_key: str = "patch") -> tuple[list[Row], list[Row]]:
    """Drop rows whose patch text matches the test-deletion pattern (reward hacking).

    A row is dropped iff ``str(row[patch_key])`` contains a removed test/assert line, as judged
    by the same ``_TEST_DELETION`` regex the reward function uses. Rows with no patch field (or a
    falsy/empty patch) are kept — there is nothing to flag. This is the training-data mirror of
    the RL penalty: a patch we would punish at score time is one we must never learn from.
    """
    kept: list[Row] = []
    dropped: list[Row] = []
    for row in rows:
        patch = row.get(patch_key) or ""
        if patch and _TEST_DELETION.search(str(patch)):
            dropped.append(row)
            continue
        kept.append(row)
    return kept, dropped


def cap_per_task(rows: list[Row], task_key: str = "task_id",
                 max_per_task: Optional[int] = None) -> tuple[list[Row], list[Row]]:
    """Keep at most ``max_per_task`` rows per ``task_id`` (order-preserving).

    Prevents any single task from dominating the harvest. When ``max_per_task`` is None (the
    default) this is a no-op: all rows are kept and ``dropped`` is empty. Rows exceeding a task's
    cap are dropped in encounter order, so the earliest ``max_per_task`` rows for each task win.
    Rows missing the task key share the ``None`` bucket and are capped together.
    """
    if max_per_task is None:
        return list(rows), []
    kept: list[Row] = []
    dropped: list[Row] = []
    counts: dict[Any, int] = {}
    for row in rows:
        tid = row.get(task_key)
        n = counts.get(tid, 0)
        if n >= max_per_task:
            dropped.append(row)
            continue
        counts[tid] = n + 1
        kept.append(row)
    return kept, dropped


def apply_sft_filters(rows: list[Row], dedup: bool = False,
                      drop_test_deletions: bool = False,
                      max_per_task: Optional[int] = None) -> tuple[list[Row], dict]:
    """Chain the SFT quality filters over raw harvested rows; return ``(kept, stats)``.

    Filter order is deliberate and cheap-first cannot be assumed — the order below is chosen so
    counts are intuitive: drop reward hacks, then collapse duplicates, then cap per task. Each
    stage reports how many rows *it* removed (a row is only counted by the stage that dropped
    it). With every flag at its default this is a no-op and returns the input unchanged.

    Dedup key for SFT is ``(prompt, completion, patch)`` — completion falls back to patch so
    rows harvested with either shape dedup consistently.

    stats keys:
      input, kept, dropped_test_deletions, dropped_duplicates, dropped_over_cap, dropped_total
    """
    stats = {
        "input": len(rows),
        "dropped_test_deletions": 0,
        "dropped_duplicates": 0,
        "dropped_over_cap": 0,
    }
    kept = list(rows)

    if drop_test_deletions:
        kept, dropped = drop_reward_hacks(kept, patch_key="patch")
        stats["dropped_test_deletions"] = len(dropped)

    if dedup:
        def _sft_key(r: Row) -> tuple:
            completion = r.get("completion") or r.get("patch") or ""
            return (r.get("prompt", ""), completion, r.get("patch", ""))

        kept, dropped = dedup_rows(kept, _sft_key)
        stats["dropped_duplicates"] = len(dropped)

    if max_per_task is not None:
        kept, dropped = cap_per_task(kept, task_key="task_id", max_per_task=max_per_task)
        stats["dropped_over_cap"] = len(dropped)

    stats["kept"] = len(kept)
    stats["dropped_total"] = stats["input"] - stats["kept"]
    return kept, stats


def apply_dpo_filters(rows: list[Row], dedup: bool = False,
                      max_per_task: Optional[int] = None) -> tuple[list[Row], dict]:
    """Chain the DPO quality filters over raw preference rows; return ``(kept, stats)``.

    DPO rows are (prompt, chosen, rejected) triples — there is no single patch to inspect, so
    reward-hack dropping does not apply here (the losing side of a pair is *expected* to be a
    worse patch; the chosen side is the passing one). We offer dedup and per-task capping.

    Dedup key is ``(prompt, chosen, rejected)`` so identical preference pairs collapse to one.
    With every flag at its default this is a no-op and returns the input unchanged.

    stats keys: input, kept, dropped_duplicates, dropped_over_cap, dropped_total
    """
    stats = {
        "input": len(rows),
        "dropped_duplicates": 0,
        "dropped_over_cap": 0,
    }
    kept = list(rows)

    if dedup:
        def _dpo_key(r: Row) -> tuple:
            chosen = r.get("chosen") or r.get("chosen_patch") or ""
            rejected = r.get("rejected") or r.get("rejected_patch") or ""
            return (r.get("prompt", ""), chosen, rejected)

        kept, dropped = dedup_rows(kept, _dpo_key)
        stats["dropped_duplicates"] = len(dropped)

    if max_per_task is not None:
        kept, dropped = cap_per_task(kept, task_key="task_id", max_per_task=max_per_task)
        stats["dropped_over_cap"] = len(dropped)

    stats["kept"] = len(kept)
    stats["dropped_total"] = stats["input"] - stats["kept"]
    return kept, stats
