"""Turn harvested trajectory datasets into training-ready files (the data->training bridge).

The loop's storage layer writes three JSONL streams (see storage/store.py):
  - sft.jsonl    : winning trajectory  -> {prompt, completion, patch, ...}
  - dpo.jsonl    : same task           -> {prompt, chosen, rejected, ...}
  - repair.jsonl : broken+error        -> {broken_patch, verifier_error, fixed_patch, ...}

This module reshapes them into the formats the trainers expect:
  build_sft -> chat JSONL  {"messages": [system, user, assistant]}   (HF SFTTrainer)
  build_dpo -> preference  {"prompt", "chosen", "rejected"}          (TRL DPOTrainer)

repair rows are folded into SFT as extra (broken patch + verifier error -> fixed patch) examples.
Pure standard library — no torch/transformers needed just to format data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from forgeloop.agents.prompts import CODER_SYSTEM
from forgeloop.config import DATASET_DIR


def _read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return len(rows)


def build_sft(dataset_dir: Optional[Path] = None, out_path: Optional[Path] = None,
              include_repair: bool = True) -> tuple[Path, int]:
    """Build a chat-format SFT file from sft.jsonl (+ repair.jsonl). Returns (path, n_rows)."""
    dataset_dir = Path(dataset_dir or DATASET_DIR)
    rows: list[dict] = []

    for r in _read_jsonl(dataset_dir / "sft.jsonl"):
        prompt = r.get("prompt", "")
        completion = r.get("completion") or r.get("patch") or ""
        if not prompt or not completion:
            continue
        rows.append({"messages": [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]})

    if include_repair:
        for r in _read_jsonl(dataset_dir / "repair.jsonl"):
            broken = r.get("broken_patch", "")
            error = r.get("verifier_error", "")
            fixed = r.get("fixed_patch", "")
            if not fixed or not (broken or error):
                continue
            user = (
                "A patch failed the verifier. Repair it so the checks pass.\n\n"
                f"# Broken patch\n{broken}\n\n# Verifier error\n{error}"
            )
            rows.append({"messages": [
                {"role": "system", "content": CODER_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": fixed},
            ]})

    out_path = Path(out_path) if out_path else dataset_dir / "train" / "sft_chat.jsonl"
    n = _write_jsonl(out_path, rows)
    return out_path, n


def build_dpo(dataset_dir: Optional[Path] = None,
              out_path: Optional[Path] = None) -> tuple[Path, int]:
    """Build a preference file from dpo.jsonl. Returns (path, n_rows)."""
    dataset_dir = Path(dataset_dir or DATASET_DIR)
    rows: list[dict] = []
    for r in _read_jsonl(dataset_dir / "dpo.jsonl"):
        prompt = r.get("prompt", "")
        chosen = r.get("chosen") or r.get("chosen_patch") or ""
        rejected = r.get("rejected") or r.get("rejected_patch") or ""
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    out_path = Path(out_path) if out_path else dataset_dir / "train" / "dpo_pairs.jsonl"
    n = _write_jsonl(out_path, rows)
    return out_path, n
