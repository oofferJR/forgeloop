"""OFFLINE unit tests for prioritized experience replay (RLEP, arxiv 2507.07451).

PURE stdlib target: forgeloop/training/replay.py imports only `json` + `math`, so these tests run
with ZERO ML deps (no torch/numpy). We drive them over a SYNTHETIC harvested dataset dir whose
JSONL rows have the exact shapes store.py::export_datasets writes (sft/dpo/repair), and assert the
priority is grounded ONLY in real harvested signals:

  * a verified-pass row (sft winning row) OUTRANKS a bare/unverified row,
  * a harder-won solution (a repair whose fix followed a real failure) OUTRANKS an easy first-try one,
  * recency breaks ties (later-harvested == fresher == higher priority),
  * alpha == 0 -> UNIFORM sampling probs; larger alpha -> SHARPER (probs concentrate on the top row),
  * probs always sum to 1,
  * a missing dataset dir -> an empty buffer (never raises),
  * import boundary: importing replay does NOT drag in torch (subprocess purity).

Runnable as `python tests/test_replay.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import replay  # noqa: E402
from forgeloop.training.replay import (  # noqa: E402
    build_replay_buffer,
    replay_dry_run,
    replay_priority,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _seed_dataset(d: Path) -> None:
    """Write a synthetic harvest with the EXACT row shapes store.py::export_datasets emits."""
    # sft.jsonl: winning trajectories == REAL verified passes.
    _write_jsonl(d / "sft.jsonl", [
        {"task_id": "t1", "language": "python", "task_type": "bugfix", "kind": "sft",
         "prompt": "fix t1", "completion": "resp1", "patch": "diff1", "files_changed": ["a.py"]},
        {"task_id": "t2", "language": "python", "task_type": "bugfix", "kind": "sft",
         "prompt": "fix t2", "completion": "resp2", "patch": "diff2", "files_changed": ["b.py"]},
    ])
    # dpo.jsonl: a contested win (both a pass and a fail were harvested for this task).
    _write_jsonl(d / "dpo.jsonl", [
        {"task_id": "t1", "language": "python", "task_type": "bugfix", "kind": "dpo",
         "prompt": "fix t1", "chosen": "resp1", "rejected": "bad1",
         "chosen_patch": "diff1", "rejected_patch": "baddiff1",
         "rejected_failure_type": "test_failure"},
    ])
    # repair.jsonl: a fix authored in response to a REAL verifier error; fixed_passed marks whether
    # the fix then verified.
    _write_jsonl(d / "repair.jsonl", [
        {"task_id": "t3", "language": "python", "task_type": "bugfix", "kind": "repair",
         "failure_type": "test_failure", "broken_patch": "broken3",
         "verifier_error": "AssertionError", "fixed_patch": "fixed3", "fixed_passed": True},
    ])


def test_verified_pass_outranks_bare_row():
    """An sft winning row (real verified pass) must out-prioritize a bare/unverified row."""
    sft_row = {"task_id": "t1", "kind": "sft", "prompt": "p", "completion": "c", "patch": "d"}
    bare_row = {"task_id": "tX", "kind": None, "prompt": "p"}  # no pass evidence
    # Same recency (both index None) so the verified term is what decides the ordering.
    assert replay_priority(sft_row) > replay_priority(bare_row), (
        replay_priority(sft_row), replay_priority(bare_row))

    # The verified term is DOMINANT: even a bare row given max difficulty+recency can't beat a
    # verified row lacking them. (Anchoring invariant — mirrors reward_dense's all-pass anchor.)
    bare_boosted = {"task_id": "tX", "kind": "dpo", "rejected_failure_type": "test_failure",
                    "_replay_index": 9}
    verified_plain = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d",
                      "_replay_index": 0}
    assert replay_priority(verified_plain, now_index=9) > replay_priority(bare_boosted, now_index=9), (
        replay_priority(verified_plain, now_index=9), replay_priority(bare_boosted, now_index=9))
    print("PASS test_verified_pass_outranks_bare_row")


def test_harder_won_outranks_easy():
    """A harder-won solution (followed a REAL failure) outranks an easy first-try pass.

    Hold the verified status EQUAL (both are verified passes) so difficulty is the deciding term:
    a repair whose fix passed (recovered from a real failure) vs a plain first-try sft win."""
    easy_sft = {"task_id": "t2", "kind": "sft", "completion": "c", "patch": "d"}  # first-try win
    hard_repair = {"task_id": "t3", "kind": "repair", "fixed_passed": True,
                   "verifier_error": "AssertionError"}  # verified recovery from a real failure
    # Both verified -> equal verified term; the repair's difficulty must break the tie upward.
    assert replay_priority(hard_repair) > replay_priority(easy_sft), (
        replay_priority(hard_repair), replay_priority(easy_sft))

    # A multi-attempt sft win is harder-won than a first-try one (difficulty read off `attempts`).
    multi = {"task_id": "t9", "kind": "sft", "completion": "c", "patch": "d", "attempts": 4}
    assert replay_priority(multi) > replay_priority(easy_sft), (
        replay_priority(multi), replay_priority(easy_sft))
    print("PASS test_harder_won_outranks_easy")


def test_recency_breaks_ties():
    """Among otherwise-identical rows, the later-harvested (higher index) one ranks higher."""
    older = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d", "_replay_index": 0}
    newer = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d", "_replay_index": 9}
    now = 9
    p_old = replay_priority(older, now_index=now)
    p_new = replay_priority(newer, now_index=now)
    assert p_new > p_old, (p_new, p_old)

    # With no recency info at all (both indices absent) the two are exactly equal — recency
    # contributes a constant 0.0 and never fabricates an ordering.
    a = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d"}
    b = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d"}
    assert replay_priority(a) == replay_priority(b)
    print("PASS test_recency_breaks_ties")


def test_priority_is_non_negative_even_with_pathological_weights():
    """replay_priority never returns a negative number, whatever weights a caller passes."""
    row = {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "d", "_replay_index": 3}
    neg = replay_priority(row, now_index=3,
                          weights={"verified": -100.0, "difficulty": -100.0, "recency": -100.0})
    assert neg >= 0.0, neg
    print("PASS test_priority_is_non_negative_even_with_pathological_weights")


def test_alpha_zero_is_uniform_and_larger_alpha_is_sharper():
    """alpha=0 -> uniform probs; larger alpha -> sharper (top row's prob grows). Probs sum to 1."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)

        uni = build_replay_buffer(dataset_dir=d, alpha=0.0)
        n = uni["total"]
        assert n == 4, n  # 2 sft + 1 dpo + 1 repair
        # Uniform: every prob == 1/n.
        for e in uni["buffer"]:
            assert abs(e["prob"] - 1.0 / n) < 1e-12, e
        assert abs(sum(e["prob"] for e in uni["buffer"]) - 1.0) < 1e-9

        soft = build_replay_buffer(dataset_dir=d, alpha=1.0)
        sharp = build_replay_buffer(dataset_dir=d, alpha=4.0)
        # buffers are sorted highest-prob-first; entry 0 is the top experience.
        top_soft = soft["buffer"][0]["prob"]
        top_sharp = sharp["buffer"][0]["prob"]
        # Sharpening concentrates mass on the top row: its prob strictly grows with alpha, and both
        # exceed the uniform baseline.
        assert top_sharp > top_soft > 1.0 / n, (top_sharp, top_soft, 1.0 / n)

        for buf in (soft, sharp):
            assert abs(sum(e["prob"] for e in buf["buffer"]) - 1.0) < 1e-9, buf["alpha"]
        print("PASS test_alpha_zero_is_uniform_and_larger_alpha_is_sharper")


def test_buffer_ranks_verified_and_hard_rows_at_the_top():
    """End-to-end over the synthetic harvest: the top-prob entry is a verified pass, and no
    unverified row outranks a verified one."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)
        buf = build_replay_buffer(dataset_dir=d, alpha=1.0)

        entries = buf["buffer"]
        # The single dpo row (the only non-verified row here) must not sit above every verified row.
        dpo_probs = [e["prob"] for e in entries if e["kind"] == "dpo"]
        verified_probs = [e["prob"] for e in entries if e["kind"] in ("sft", "repair")]
        assert dpo_probs and verified_probs
        assert max(verified_probs) > max(dpo_probs), (verified_probs, dpo_probs)

        # priority_stats are internally consistent.
        stats = buf["priority_stats"]
        assert stats["min"] <= stats["mean"] <= stats["max"], stats
        assert stats["min"] > 0.0  # every harvested row has a positive floor priority
        # source_files reflect exactly the files we wrote.
        assert buf["source_files"] == ["sft.jsonl", "dpo.jsonl", "repair.jsonl"], buf["source_files"]
        print("PASS test_buffer_ranks_verified_and_hard_rows_at_the_top")


def test_missing_dir_gives_empty_buffer():
    """A missing dataset dir yields an empty buffer and never raises."""
    missing = Path(tempfile.gettempdir()) / "forgeloop_replay_does_not_exist_zzz"
    assert not missing.exists()
    buf = build_replay_buffer(dataset_dir=missing, alpha=1.0)
    assert buf["total"] == 0 and buf["buffer"] == [], buf
    assert buf["priority_stats"] == {"min": 0.0, "max": 0.0, "mean": 0.0, "total": 0.0}, buf
    assert buf["source_files"] == []
    print("PASS test_missing_dir_gives_empty_buffer")


def test_empty_dir_gives_empty_buffer():
    """An existing but empty dataset dir also yields an empty buffer (no source files)."""
    with tempfile.TemporaryDirectory() as td:
        buf = build_replay_buffer(dataset_dir=Path(td), alpha=1.0)
        assert buf["total"] == 0 and buf["buffer"] == [], buf
        print("PASS test_empty_dir_gives_empty_buffer")


def test_dedup_degrades_gracefully_when_sig_dedup_absent():
    """dedup=True collapses exact-duplicate rows via the local fallback (sig_dedup absent today)."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Two IDENTICAL sft winning rows + one distinct -> dedup keeps 2.
        _write_jsonl(d / "sft.jsonl", [
            {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "same"},
            {"task_id": "t1", "kind": "sft", "completion": "c", "patch": "same"},
            {"task_id": "t2", "kind": "sft", "completion": "c2", "patch": "other"},
        ])
        raw = build_replay_buffer(dataset_dir=d, alpha=1.0, dedup=False)
        ded = build_replay_buffer(dataset_dir=d, alpha=1.0, dedup=True)
        assert raw["total"] == 3, raw["total"]
        assert ded["total"] == 2, ded["total"]
        assert abs(sum(e["prob"] for e in ded["buffer"]) - 1.0) < 1e-9
        print("PASS test_dedup_degrades_gracefully_when_sig_dedup_absent")


def test_replay_dry_run_plan():
    """replay_dry_run returns a torch-free plan reading alpha off a cfg-like object."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)

        class _Cfg:
            replay_alpha = 2.0
            replay_file = str(d)  # a dir path
            replay_dedup = False

        plan = replay_dry_run(_Cfg(), dataset_dir=None)
        assert plan["mode"] == "replay-dry-run", plan
        assert plan["buffer_size"] == 4, plan
        assert plan["alpha"] == 2.0, plan
        assert set(plan["priority_stats"]) == {"min", "max", "mean"}, plan
        assert plan["source_files"] == ["sft.jsonl", "dpo.jsonl", "repair.jsonl"], plan

        # Explicit dataset_dir arg overrides cfg.replay_file.
        plan2 = replay_dry_run(_Cfg(), dataset_dir=d)
        assert plan2["buffer_size"] == 4, plan2

        # A missing dir -> a valid empty plan (never raises).
        empty = replay_dry_run(_Cfg(), dataset_dir=Path(td) / "nope")
        assert empty["buffer_size"] == 0, empty
        print("PASS test_replay_dry_run_plan")


def test_import_is_pure_stdlib_no_torch():
    """replay must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY replay and asserts torch/numpy never landed in sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import replay; "
        "assert 'torch' not in sys.modules, 'replay import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'replay import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "replay import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_verified_pass_outranks_bare_row()
    test_harder_won_outranks_easy()
    test_recency_breaks_ties()
    test_priority_is_non_negative_even_with_pathological_weights()
    test_alpha_zero_is_uniform_and_larger_alpha_is_sharper()
    test_buffer_ranks_verified_and_hard_rows_at_the_top()
    test_missing_dir_gives_empty_buffer()
    test_empty_dir_gives_empty_buffer()
    test_dedup_degrades_gracefully_when_sig_dedup_absent()
    test_replay_dry_run_plan()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
