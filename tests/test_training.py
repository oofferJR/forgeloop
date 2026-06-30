"""Tests for the LoRA trainer's torch-free surface: config loading + dry-run validation.
The actual train() path needs torch/transformers/peft/trl and is exercised by the smoke run,
not here. No heavy deps required for these tests."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.train_lora import TrainConfig, dpo_dry_run, dry_run  # noqa: E402


def _seed_sft(path: Path) -> None:
    row = {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")


def test_dry_run_reports_plan():
    with tempfile.TemporaryDirectory() as td:
        sft = Path(td) / "sft.jsonl"
        _seed_sft(sft)
        cfg = TrainConfig(sft_file=str(sft))
        plan = dry_run(cfg)
        assert plan["sft_rows"] == 2, plan
        assert plan["base_model"].startswith("Qwen/")
        assert plan["effective_batch"] == cfg.batch_size * cfg.grad_accum
    print("PASS test_dry_run_reports_plan")


def test_dry_run_missing_file_raises():
    cfg = TrainConfig(sft_file="does/not/exist.jsonl")
    try:
        dry_run(cfg)
    except FileNotFoundError:
        print("PASS test_dry_run_missing_file_raises")
    else:
        raise AssertionError("expected FileNotFoundError for a missing SFT file")


def test_from_yaml_loads_config():
    cfg = TrainConfig.from_yaml(ROOT / "configs" / "training.yaml")
    assert cfg.base_model == "Qwen/Qwen2.5-Coder-0.5B-Instruct", cfg.base_model
    assert cfg.lora_r == 16 and cfg.use_qlora is True
    print("PASS test_from_yaml_loads_config")


def test_dry_run_rejects_rows_without_messages():
    with tempfile.TemporaryDirectory() as td:
        sft = Path(td) / "bad.jsonl"
        sft.write_text(json.dumps({"prompt": "no messages key"}) + "\n", encoding="utf-8")
        try:
            dry_run(TrainConfig(sft_file=str(sft)))
        except ValueError:
            print("PASS test_dry_run_rejects_rows_without_messages")
        else:
            raise AssertionError("expected ValueError for a row missing 'messages'")


def test_dpo_dry_run_reports_plan():
    with tempfile.TemporaryDirectory() as td:
        dpo = Path(td) / "dpo.jsonl"
        row = {"prompt": "p", "chosen": "good", "rejected": "bad"}
        dpo.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
        plan = dpo_dry_run(TrainConfig(dpo_file=str(dpo)))
        assert plan["mode"] == "dpo-dry-run" and plan["dpo_pairs"] == 2, plan
    print("PASS test_dpo_dry_run_reports_plan")


def test_dpo_dry_run_rejects_missing_field():
    with tempfile.TemporaryDirectory() as td:
        dpo = Path(td) / "bad.jsonl"
        dpo.write_text(json.dumps({"prompt": "p", "chosen": "c"}) + "\n", encoding="utf-8")
        try:
            dpo_dry_run(TrainConfig(dpo_file=str(dpo)))
        except ValueError:
            print("PASS test_dpo_dry_run_rejects_missing_field")
        else:
            raise AssertionError("expected ValueError for a DPO row missing 'rejected'")


def main() -> int:
    test_dry_run_reports_plan()
    test_dry_run_missing_file_raises()
    test_from_yaml_loads_config()
    test_dry_run_rejects_rows_without_messages()
    test_dpo_dry_run_reports_plan()
    test_dpo_dry_run_rejects_missing_field()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
