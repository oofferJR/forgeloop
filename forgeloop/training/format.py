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
from forgeloop.training.dataset_filter import apply_dpo_filters, apply_sft_filters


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
              include_repair: bool = True, dedup: bool = False,
              drop_test_deletions: bool = False, max_per_task: Optional[int] = None,
              minhash_dedup: bool = False, minhash_threshold: float = 0.8,
              log=print) -> tuple[Path, int]:
    """Build a chat-format SFT file from sft.jsonl (+ repair.jsonl). Returns (path, n_rows)."""
    dataset_dir = Path(dataset_dir or DATASET_DIR)
    rows: list[dict] = []

    _raw = _read_jsonl(dataset_dir / "sft.jsonl")
    if dedup or drop_test_deletions or max_per_task is not None:
        _raw, _stats = apply_sft_filters(_raw, dedup=dedup,
                                         drop_test_deletions=drop_test_deletions,
                                         max_per_task=max_per_task)
        log(f"  sft filters: kept {_stats['kept']}/{_stats['input']} "
            f"(test_deletions={_stats['dropped_test_deletions']}, "
            f"duplicates={_stats['dropped_duplicates']}, "
            f"over_cap={_stats['dropped_over_cap']})")
    if minhash_dedup and _raw:
        # Upgrade-4: collapse NEAR-duplicate rows the exact-hash --dedup filter above misses,
        # keyed on each row's EXECUTED per-check signature (falls back to patch text). Lazy import
        # keeps format.py pure-stdlib until this opt-in path runs. Order-preserving; keeps the first
        # occurrence of each near-dup family.
        from forgeloop.training import sig_dedup as _sig_dedup_mod
        _before = len(_raw)
        _raw, _near_dropped = _sig_dedup_mod.dedup_by_minhash(
            _raw, key=_sig_dedup_mod.exec_signature_key, threshold=minhash_threshold)
        log(f"  sft minhash-dedup: kept {len(_raw)}/{_before} "
            f"(near_duplicates={len(_near_dropped)}, threshold={minhash_threshold})")
    for r in _raw:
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


def build_dpo(dataset_dir: Optional[Path] = None, out_path: Optional[Path] = None,
              dedup: bool = False, max_per_task: Optional[int] = None,
              log=print) -> tuple[Path, int]:
    """Build a preference file from dpo.jsonl. Returns (path, n_rows)."""
    dataset_dir = Path(dataset_dir or DATASET_DIR)
    rows: list[dict] = []
    _raw = _read_jsonl(dataset_dir / "dpo.jsonl")
    if dedup or max_per_task is not None:
        _raw, _stats = apply_dpo_filters(_raw, dedup=dedup, max_per_task=max_per_task)
        log(f"  dpo filters: kept {_stats['kept']}/{_stats['input']} "
            f"(duplicates={_stats['dropped_duplicates']}, "
            f"over_cap={_stats['dropped_over_cap']})")
    for r in _raw:
        prompt = r.get("prompt", "")
        chosen = r.get("chosen") or r.get("chosen_patch") or ""
        rejected = r.get("rejected") or r.get("rejected_patch") or ""
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    out_path = Path(out_path) if out_path else dataset_dir / "train" / "dpo_pairs.jsonl"
    n = _write_jsonl(out_path, rows)
    return out_path, n
