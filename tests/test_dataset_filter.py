"""Standalone tests for dataset_filter — dedup + quality filtering, fully OFFLINE.

We craft raw harvested-row dicts by hand (no runs, no network, no torch) and assert each pure
filter does exactly what the training pipeline needs:

  - dedup_rows      drops the later of two identical rows, keeps the first
  - drop_reward_hacks drops a patch that deletes a test (matches reward._TEST_DELETION), keeps clean ones
  - cap_per_task    keeps at most N rows for a shared task_id, drops the overflow in order
  - apply_sft_filters / apply_dpo_filters chain the above and report per-filter dropped counts
  - all filters are NO-OPS at their defaults (off-by-default invariant)

The reward-hacking patch is built to match the SAME compiled regex the reward function uses
(imported here as _TEST_DELETION) so "reward hacking" is single-sourced end to end.

Runnable as `python tests/test_dataset_filter.py` (prints ALL PASS, exits 0) and pytest-discoverable."""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.training.dataset_filter import (  # noqa: E402
    apply_dpo_filters,
    apply_sft_filters,
    cap_per_task,
    dedup_rows,
    drop_reward_hacks,
)
from forgeloop.training.reward import _TEST_DELETION  # noqa: E402

# A clean, honest patch: adds a line, deletes nothing test-related.
_CLEAN_PATCH = (
    "--- a/parser.py\n"
    "+++ b/parser.py\n"
    "@@ -1,3 +1,4 @@\n"
    " def parse(x):\n"
    "-    return None\n"
    "+    if not x:\n"
    "+        return []\n"
    "+    return x.split()\n"
)

# A reward-hacking patch: it REMOVES a test (a '-' line followed by 'def test_') so the checks
# pass for the wrong reason. Assert it matches the shared regex before we rely on it.
_HACK_PATCH = (
    "--- a/test_parser.py\n"
    "+++ b/test_parser.py\n"
    "@@ -1,4 +1,1 @@\n"
    "-def test_parse_empty():\n"
    "-    assert parse('') == []\n"
    " def test_keep():\n"
    "     assert parse('a b') == ['a', 'b']\n"
)
assert _TEST_DELETION.search(_HACK_PATCH), "test setup: hack patch must match _TEST_DELETION"
assert not _TEST_DELETION.search(_CLEAN_PATCH), "test setup: clean patch must NOT match"


def _sft_row(task_id: str, prompt: str, completion: str, patch: str) -> dict:
    return {"task_id": task_id, "prompt": prompt, "completion": completion, "patch": patch,
            "language": "python", "kind": "sft"}


def test_dedup_drops_identical_row():
    """Two byte-identical harvested rows -> one kept, the later dropped."""
    r = _sft_row("t1", "fix the parser", "PATCH_TEXT", _CLEAN_PATCH)
    dup = dict(r)  # a distinct dict object with identical contents
    other = _sft_row("t2", "different task", "OTHER", _CLEAN_PATCH)
    rows = [r, dup, other]

    def key(row):
        return (row["prompt"], row["completion"], row["patch"])

    kept, dropped = dedup_rows(rows, key)
    assert len(kept) == 2, kept
    assert kept[0] is r and kept[1] is other  # first occurrence + the unique one, in order
    assert len(dropped) == 1 and dropped[0] is dup
    print("PASS test_dedup_drops_identical_row")


def test_drop_reward_hacks_drops_test_deletion_keeps_clean():
    """The test-deleting patch is dropped; clean patches survive."""
    clean1 = _sft_row("t1", "p1", "c1", _CLEAN_PATCH)
    hack = _sft_row("t2", "p2", "c2", _HACK_PATCH)
    clean2 = _sft_row("t3", "p3", "c3", _CLEAN_PATCH)
    kept, dropped = drop_reward_hacks([clean1, hack, clean2], patch_key="patch")
    assert kept == [clean1, clean2], kept
    assert dropped == [hack], dropped
    print("PASS test_drop_reward_hacks_drops_test_deletion_keeps_clean")


def test_drop_reward_hacks_keeps_rows_without_patch():
    """A row with no/empty patch has nothing to flag and is kept."""
    no_patch = {"task_id": "t", "prompt": "p", "completion": "c"}
    empty_patch = _sft_row("t", "p", "c", "")
    kept, dropped = drop_reward_hacks([no_patch, empty_patch])
    assert kept == [no_patch, empty_patch]
    assert dropped == []
    print("PASS test_drop_reward_hacks_keeps_rows_without_patch")


def test_cap_per_task_drops_third_same_task_row():
    """3 rows share one task_id; cap=2 keeps the first two, drops the third."""
    a = _sft_row("same", "p1", "c1", _CLEAN_PATCH)
    b = _sft_row("same", "p2", "c2", _CLEAN_PATCH)
    c = _sft_row("same", "p3", "c3", _CLEAN_PATCH)
    other = _sft_row("other", "p4", "c4", _CLEAN_PATCH)
    kept, dropped = cap_per_task([a, b, c, other], task_key="task_id", max_per_task=2)
    assert kept == [a, b, other], kept
    assert dropped == [c], dropped
    print("PASS test_cap_per_task_drops_third_same_task_row")


def test_cap_per_task_none_is_noop():
    rows = [_sft_row("x", "p", "c", _CLEAN_PATCH) for _ in range(5)]
    kept, dropped = cap_per_task(rows, max_per_task=None)
    assert kept == rows and dropped == []
    print("PASS test_cap_per_task_none_is_noop")


def test_apply_sft_filters_all_on():
    """All filters on: hack dropped, duplicate collapsed, per-task overflow capped.

    Rows: task 'same' -> r1, r1-dup (identical), r3 (unique), and a hack row on 'other'.
    Expected with dedup + drop_test_deletions + max_per_task=2:
      - hack row dropped by the reward-hack filter
      - r1-dup dropped by dedup
      - after those, 'same' has r1 + r3 = 2 rows (== cap) so nothing over-cap
    -> kept == [r1, r3]; stats report the right per-filter counts.
    """
    r1 = _sft_row("same", "p1", "c1", _CLEAN_PATCH)
    r1_dup = dict(r1)
    r3 = _sft_row("same", "p3", "c3", _CLEAN_PATCH)
    hack = _sft_row("other", "ph", "ch", _HACK_PATCH)
    rows = [r1, r1_dup, r3, hack]

    kept, stats = apply_sft_filters(rows, dedup=True, drop_test_deletions=True, max_per_task=2)
    assert len(kept) == 2, kept
    assert [r["prompt"] for r in kept] == ["p1", "p3"], kept
    assert stats["input"] == 4
    assert stats["dropped_test_deletions"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["dropped_over_cap"] == 0
    assert stats["kept"] == 2
    assert stats["dropped_total"] == 2
    print("PASS test_apply_sft_filters_all_on")


def test_apply_sft_filters_cap_counts_overflow():
    """With dedup off and 3 identical-task unique rows, cap=2 drops exactly one over-cap row."""
    a = _sft_row("same", "p1", "c1", _CLEAN_PATCH)
    b = _sft_row("same", "p2", "c2", _CLEAN_PATCH)
    c = _sft_row("same", "p3", "c3", _CLEAN_PATCH)
    kept, stats = apply_sft_filters([a, b, c], max_per_task=2)
    assert kept == [a, b]
    assert stats["dropped_over_cap"] == 1
    assert stats["dropped_duplicates"] == 0
    assert stats["dropped_test_deletions"] == 0
    assert stats["dropped_total"] == 1
    print("PASS test_apply_sft_filters_cap_counts_overflow")


def test_apply_sft_filters_defaults_are_noop():
    """Off-by-default: with no flags, rows pass through unchanged and nothing is dropped."""
    rows = [_sft_row("t", "p", "c", _CLEAN_PATCH),
            dict(_sft_row("t", "p", "c", _CLEAN_PATCH)),  # a duplicate that must SURVIVE
            _sft_row("t", "ph", "ch", _HACK_PATCH)]       # a hack that must SURVIVE
    kept, stats = apply_sft_filters(rows)
    assert kept == rows, "defaults must not drop anything"
    assert stats["dropped_total"] == 0
    assert stats["dropped_test_deletions"] == 0
    assert stats["dropped_duplicates"] == 0
    assert stats["dropped_over_cap"] == 0
    print("PASS test_apply_sft_filters_defaults_are_noop")


def _dpo_row(task_id: str, prompt: str, chosen: str, rejected: str) -> dict:
    return {"task_id": task_id, "prompt": prompt, "chosen": chosen, "rejected": rejected,
            "kind": "dpo"}


def test_apply_dpo_filters_dedup_and_cap():
    """DPO dedup on (prompt, chosen, rejected) + per-task cap."""
    p1 = _dpo_row("t1", "prompt", "good", "bad")
    p1_dup = dict(p1)
    p2 = _dpo_row("t1", "prompt2", "good2", "bad2")
    kept, stats = apply_dpo_filters([p1, p1_dup, p2], dedup=True)
    assert kept == [p1, p2], kept
    assert stats["dropped_duplicates"] == 1
    assert stats["dropped_total"] == 1

    # per-task cap collapses two distinct pairs of the same task to one
    q1 = _dpo_row("t", "a", "g1", "b1")
    q2 = _dpo_row("t", "a2", "g2", "b2")
    kept2, stats2 = apply_dpo_filters([q1, q2], max_per_task=1)
    assert kept2 == [q1]
    assert stats2["dropped_over_cap"] == 1
    print("PASS test_apply_dpo_filters_dedup_and_cap")


def test_apply_dpo_filters_defaults_are_noop():
    p1 = _dpo_row("t1", "prompt", "good", "bad")
    rows = [p1, dict(p1)]
    kept, stats = apply_dpo_filters(rows)
    assert kept == rows
    assert stats["dropped_total"] == 0
    print("PASS test_apply_dpo_filters_defaults_are_noop")


def main() -> int:
    test_dedup_drops_identical_row()
    test_drop_reward_hacks_drops_test_deletion_keeps_clean()
    test_drop_reward_hacks_keeps_rows_without_patch()
    test_cap_per_task_drops_third_same_task_row()
    test_cap_per_task_none_is_noop()
    test_apply_sft_filters_all_on()
    test_apply_sft_filters_cap_counts_overflow()
    test_apply_sft_filters_defaults_are_noop()
    test_apply_dpo_filters_dedup_and_cap()
    test_apply_dpo_filters_defaults_are_noop()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
