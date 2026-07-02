"""Trained verifier (Outcome Reward Model) — predict P(the real verifier passes) for a patch.

**reward = reality** still holds: the ground truth is, as always, the real verifier/compiler/tests.
This module never invents an opinion of correctness. Instead it LEARNS to *predict* the verdict the
real judge would hand down, so we can rank N candidate patches cheaply and run the actual tests only
on the most promising one (the SWE-Gym ORM trick: log-linear best-of-N gains with no RL).

The training data is free. forgeloop already stores every attempt of every trajectory at
runs/<task>/<ts>/trajectory.json, and every attempt is already LABELED by its REAL verdict
("passed" -> 1, "failed" -> 0). We harvest those rows, build a binary sequence-classification set
of (issue/prompt + candidate patch) -> {passed, failed}, and LoRA-tune a tiny code model as an ORM.
At inference (forgeloop/training/select.py:VerifierScorer) the ORM scores each best-of-N candidate
WITHOUT executing it; the loop then materializes + runs the real verifier on the winner — so a wrong
ORM guess is caught by reality, never trusted blindly.

Heavy deps (torch/transformers/peft) are imported LAZILY inside train_verifier(); the package, the
dataset builder, and verifier_dry_run() all run with NONE of them installed. Mirrors the lazy-import
+ _supported() kwarg-filtering conventions of forgeloop/training/train_lora.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from forgeloop.config import RUNS_DIR
from forgeloop.training import verifier_metrics
from forgeloop.training.train_lora import (_SMOKE_MODEL, _bind_dtensor, _cuda_available,
                                          _supported)


@dataclass
class VerifierConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    out_dir: str = "models/forgeloop-verifier"
    runs_dir: str = str(RUNS_DIR)
    data_out: str = "dataset/train/verifier.jsonl"
    max_seq_len: int = 1024
    epochs: float = 1.0
    lr: float = 2e-4
    batch_size: int = 4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 0

    @classmethod
    def from_yaml(cls, path) -> "VerifierConfig":
        """Read the top-level `verifier:` section of a YAML config (mirror TrainConfig.from_yaml,
        which reads `training:`). Works even if the file has no `verifier:` section -> defaults."""
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data = data.get("verifier", {}) if isinstance(data, dict) else {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def format_verifier_input(prompt: str, patch: str) -> str:
    """The single canonical text fed to the ORM classifier.

    EXPORTED on purpose: select.py imports this so training and inference format a candidate the
    EXACT same way (a drift here would silently degrade ranking). Keep it simple + deterministic:
    the issue/prompt, then a clearly delimited candidate-patch section, then the patch."""
    prompt = prompt or ""
    patch = patch or ""
    return f"{prompt.strip()}\n\n# Candidate patch\n{patch.strip()}\n"


def build_verifier_dataset(runs_dir=None, out_path=None) -> tuple[Path, int, int, int]:
    """Harvest labeled (prompt + patch -> verdict) rows from stored trajectories.

    Pure stdlib. Walks `runs_dir` for **/trajectory.json, and for every attempt that has a real
    pass/fail verdict and a non-empty patch emits one JSONL row:
        {"text": format_verifier_input(prompt, patch), "label": 1|0, "task_id": ...}
    Attempts with verdict "error" (harness broke) or an empty patch carry no learnable signal and
    are skipped. Malformed / unreadable trajectory files are skipped too. Returns
    (out_path, n_rows, n_positive, n_negative)."""
    runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    out_path = Path(out_path) if out_path is not None else Path(VerifierConfig().data_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = n_pos = n_neg = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for tj in sorted(runs_dir.rglob("trajectory.json")):
            try:
                data = json.loads(tj.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # missing / malformed -> skip
            if not isinstance(data, dict):
                continue
            task_id = data.get("task_id", "")
            for att in data.get("attempts", []) or []:
                if not isinstance(att, dict):
                    continue
                verdict = att.get("verdict")
                if verdict not in ("passed", "failed"):
                    continue  # "error" or anything else: no clean label
                patch = att.get("patch") or ""
                if not str(patch).strip():
                    continue  # no diff -> nothing to learn from
                prompt = att.get("prompt") or ""
                label = 1 if verdict == "passed" else 0
                row = {
                    "text": format_verifier_input(str(prompt), str(patch)),
                    "label": label,
                    "task_id": task_id,
                }
                fh.write(json.dumps(row) + "\n")
                n += 1
                if label == 1:
                    n_pos += 1
                else:
                    n_neg += 1
    return out_path, n, n_pos, n_neg


def verifier_dry_run(cfg: VerifierConfig) -> dict:
    """Build/validate the harvested ORM dataset and return the plan. Imports nothing heavy."""
    out_path, n, n_pos, n_neg = build_verifier_dataset(cfg.runs_dir, cfg.data_out)
    if n == 0:
        raise ValueError(
            f"No labeled trajectories found under {cfg.runs_dir}. Run some tasks first to harvest "
            "trajectories (e.g. `forgeloop run <task>.yaml` or `forgeloop loop ...`), then "
            "`forgeloop train-verifier --dry-run` again."
        )
    return {
        "mode": "verifier-dry-run",
        "base_model": cfg.base_model,
        "rows": n,
        "positives": n_pos,
        "negatives": n_neg,
        "data_out": str(out_path),
        "out_dir": cfg.out_dir,
    }


class _TextClsDataset:
    """A plain torch.utils.data.Dataset over (text, label) rows.

    We deliberately do NOT use the `datasets` package (not installed in the offline/CI env) — the
    transformers Trainer is perfectly happy with any torch Dataset that yields a dict of tensors.
    Subclasses torch.utils.data.Dataset at construction time (lazy) so this module imports without
    torch present."""

    def __new__(cls, rows, tokenizer, max_seq_len):
        import torch
        from torch.utils.data import Dataset as _TorchDataset

        class _Impl(_TorchDataset):
            def __init__(self, rows, tokenizer, max_seq_len):
                self.rows = rows
                self.tok = tokenizer
                self.max_seq_len = max_seq_len

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, idx):
                row = self.rows[idx]
                enc = self.tok(
                    row["text"], truncation=True, max_length=self.max_seq_len,
                    padding="max_length", return_tensors="pt",
                )
                return {
                    "input_ids": enc["input_ids"][0],
                    "attention_mask": enc["attention_mask"][0],
                    "labels": torch.tensor(int(row["label"]), dtype=torch.long),
                }

        return _Impl(rows, tokenizer, max_seq_len)


def _load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _split_holdout(rows, frac: float = 0.2, seed: int = 0):
    """Group-aware held-out split for HONEST calibration: returns (holdout, train) such that no
    task_id appears in BOTH splits (otherwise AUC/ECE would be measured partly on trained-on data
    and be inflated). Deterministic (seeded). Falls back to a row-level tail split when there are
    too few distinct tasks to split by group."""
    import random

    tasks: dict = {}
    for r in rows:
        tasks.setdefault(r.get("task_id", ""), []).append(r)
    keys = sorted(tasks)
    if len(keys) < 2:
        # One task (or unlabeled) -> can't avoid within-task leakage by grouping; tail split.
        cut = max(1, int(len(rows) * frac))
        return rows[-cut:], rows[:-cut]
    random.Random(seed).shuffle(keys)
    n_hold = max(1, int(len(keys) * frac))
    hold_keys = set(keys[:n_hold])
    holdout = [r for k in keys if k in hold_keys for r in tasks[k]]
    train = [r for k in keys if k not in hold_keys for r in tasks[k]]
    return holdout, train


def train_verifier(cfg: VerifierConfig, smoke: bool = False, log=print) -> str:
    """Train the ORM: a binary sequence classifier over format_verifier_input(prompt, patch).

    Returns the output dir. Raises a clear RuntimeError naming the pip line if deps are missing."""
    try:
        import torch  # noqa: F401
        from peft import LoraConfig, get_peft_model
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  Trainer, TrainingArguments)
    except ImportError as exc:
        raise RuntimeError(
            "verifier training needs: pip install torch transformers peft. Missing: " + str(exc)
        ) from exc

    out_path, n, n_pos, n_neg = build_verifier_dataset(cfg.runs_dir, cfg.data_out)
    if n == 0:
        raise ValueError(
            f"No labeled trajectories found under {cfg.runs_dir}. Run some tasks first to harvest "
            "trajectories before training the verifier."
        )
    rows = _load_rows(out_path)
    # Batch-2 V: split a held-out slice for HONEST calibration BEFORE training — grouped by task_id
    # so no task spans both splits. Training on `train_rows` (NOT `rows`) is what makes the recorded
    # AUC/ECE a genuine held-out measurement rather than train-set self-scoring.
    if len(rows) >= 5:
        holdout, train_rows = _split_holdout(rows, frac=0.2, seed=cfg.seed)
    else:
        holdout, train_rows = [], rows
    if smoke:
        train_rows = train_rows[: min(4, len(train_rows))] or rows[: min(4, len(rows))]

    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    log(f"  [verifier] base_model={base_model} cuda={cuda} rows={n} (pos={n_pos} neg={n_neg})")

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2,
        torch_dtype=(torch.float16 if cuda and not smoke else None),
    )
    # A sequence-classification head needs a pad id to know where to read the pooled token.
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tok.pad_token_id

    _bind_dtensor()  # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute (torch 2.5)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        task_type="SEQ_CLS",
        target_modules=None if smoke else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    ds = _TextClsDataset(train_rows, tok, cfg.max_seq_len)

    out_dir = cfg.out_dir + ("-smoke" if smoke else "")
    args = TrainingArguments(**_supported(TrainingArguments.__init__, dict(
        output_dir=out_dir,
        per_device_train_batch_size=cfg.batch_size,
        num_train_epochs=cfg.epochs,
        max_steps=2 if smoke else -1,
        learning_rate=cfg.lr,
        logging_steps=1,
        save_strategy="no" if smoke else "epoch",
        report_to=[],
        seed=cfg.seed,
        # transformers won't infer CPU training — be explicit (mirror train_lora).
        use_cpu=not cuda,
        no_cuda=not cuda,  # older transformers name
        bf16=False,
        fp16=cuda and not smoke,
    )))
    trainer = Trainer(**_supported(Trainer.__init__, dict(
        model=model, args=args, train_dataset=ds,
        processing_class=tok, tokenizer=tok,  # one of these survives per transformers version
    )))
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)

    # Batch-2 V: score the held-out slice with the freshly trained model to record calibration
    # (AUC/ECE) so eval_gate can decide whether to TRUST this ORM. Empty when too little data.
    cal = {}
    if holdout:
        model.eval()
        labels = []
        scores = []
        for r in holdout:
            enc = tok(r["text"], truncation=True, max_length=cfg.max_seq_len, return_tensors="pt")
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits, dim=-1)[0]
            scores.append(float(p[1].item()))
            labels.append(int(r["label"]))
        cal = {"auc": round(verifier_metrics.auc(labels, scores), 4),
               "ece": round(verifier_metrics.ece(labels, scores, bins=10), 4),
               "n_holdout": len(holdout)}

    # Small meta so the scorer can reload + reproduce the exact input format. Record the base model
    # ACTUALLY trained against (the tiny-random _SMOKE_MODEL on a smoke run, mirroring how
    # train_lora selects _SMOKE_MODEL), so VerifierScorer reloads the matching base — otherwise a
    # smoke adapter would be loaded against the real Qwen base and shape-mismatch.
    meta = {
        "base_model": base_model,
        "max_seq_len": cfg.max_seq_len,
        "num_labels": 2,
        "format": "format_verifier_input",
        "calibration": cal,
    }
    (Path(out_dir) / "verifier_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    log(f"  [verifier] saved adapter to {out_dir}")
    return out_dir
