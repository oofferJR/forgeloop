"""Tests for the dataset formatter (sft/dpo/repair JSONL -> training-ready files).
Pure stdlib — no torch/transformers/network."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.format import build_dpo, build_sft  # noqa: E402


def _seed_dataset(d: Path) -> None:
    (d / "sft.jsonl").write_text(json.dumps({
        "task_id": "t1", "language": "python", "kind": "sft",
        "prompt": "fix the bug", "completion": '{"files": {"a.py": "x"}}', "patch": "diff",
    }) + "\n", encoding="utf-8")
    (d / "dpo.jsonl").write_text(json.dumps({
        "task_id": "t1", "kind": "dpo", "prompt": "fix the bug",
        "chosen": "good", "rejected": "bad",
    }) + "\n", encoding="utf-8")
    (d / "repair.jsonl").write_text(json.dumps({
        "task_id": "t1", "kind": "repair", "failure_type": "test_failure",
        "broken_patch": "broken", "verifier_error": "AssertionError", "fixed_patch": "fixed",
    }) + "\n", encoding="utf-8")


def test_build_sft_includes_repair():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)
        out, n = build_sft(dataset_dir=d, out_path=d / "train" / "sft.jsonl")
        assert n == 2, f"expected 1 sft + 1 repair = 2 rows, got {n}"
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        for r in rows:
            roles = [m["role"] for m in r["messages"]]
            assert roles == ["system", "user", "assistant"], roles
        # the repair row's user prompt must carry the verifier error
        assert any("AssertionError" in r["messages"][1]["content"] for r in rows)
        print("PASS test_build_sft_includes_repair")


def test_build_sft_without_repair():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)
        _out, n = build_sft(dataset_dir=d, out_path=d / "train" / "sft.jsonl",
                            include_repair=False)
        assert n == 1, f"expected only the 1 sft row, got {n}"
        print("PASS test_build_sft_without_repair")


def test_build_dpo_shape():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _seed_dataset(d)
        out, n = build_dpo(dataset_dir=d, out_path=d / "train" / "dpo.jsonl")
        assert n == 1, n
        row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        assert set(row) == {"prompt", "chosen", "rejected"}, set(row)
        assert row["chosen"] == "good" and row["rejected"] == "bad"
        print("PASS test_build_dpo_shape")


def test_dpo_drops_equal_pairs():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "dpo.jsonl").write_text(json.dumps({
            "prompt": "p", "chosen": "same", "rejected": "same",
        }) + "\n", encoding="utf-8")
        _out, n = build_dpo(dataset_dir=d, out_path=d / "train" / "dpo.jsonl")
        assert n == 0, f"identical chosen/rejected must be dropped, got {n}"
        print("PASS test_dpo_drops_equal_pairs")


def main() -> int:
    test_build_sft_includes_repair()
    test_build_sft_without_repair()
    test_build_dpo_shape()
    test_dpo_drops_equal_pairs()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
