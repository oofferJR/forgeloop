"""Verifier-gated on-policy distillation — reverse-KL imitation of a teacher, gated by REALITY.

Mechanism (Thinking Machines Lab, "On-Policy Distillation", blog post, Oct 2025 — a blog, not an
arxiv paper; cited honestly as such): the STUDENT samples trajectories; a TEACHER model provides
per-token log-probabilities over the student's own tokens; the student minimizes the per-token
REVERSE KL, KL(pi_student || pi_teacher), at every completion position. Because the states are
student-sampled, the imitation signal is dense and on-policy (unlike offline SFT on teacher text).

THE THESIS GATE (non-negotiable — this is what makes the technique admissible in ForgeLoop):
raw per-token teacher KL is a per-token LLM-as-judge, a direct violation of reward = reality. It is
redeemed by a HARD upstream filter: build_distill_dataset keeps ONLY whole trajectories whose patch
(a) PASSES the REAL verifier — the injected ``score_fn`` is an adapter over
    forgeloop.training.reward.score_completion, so "pass" means the checks actually EXECUTED green
    (RewardResult.passed is True), never a model's opinion; and
(b) survives the dataset_filter drop-hacks screening (test-deletion reward hacks are never learned
    from, mirroring the RL-time penalty).
The teacher then only ever polishes HOW verified-correct solutions are expressed token-by-token; it
can never decide WHAT counts as correct.

THESIS GUARD: the reverse-KL loss lives ONLY in this module as a SEPARATE imitation objective. It
must NEVER appear as a term in forgeloop/training/reward.py or in the GRPO advantage path — exporting
it there would reintroduce per-token model-as-judge scoring. Nothing here is imported by reward.py,
and nothing here mutates RewardWeights or reward vectors.

OFF by default / additive: this module is opt-in only. It adds no fields to shared configs, wires
into no existing trainer, and touches no existing path — when unused, behavior is byte-identical.

Structure mirrors train_grpo.py / train_lora.py: pure-stdlib at import time; distill_dry_run()
validates config + data with NO torch; train_distill(execute=True) lazily imports
torch/transformers/peft and raises a clear RuntimeError naming the missing deps on a CPU-only box.
HONESTY NOTE: the GPU loop below is built and structured to spec but has never been executed on this
CPU box (no CUDA); tests exercise only the pure dataset gate, the dry-run, and the import/GPU gates.
Run the smoke once on the GPU box before a long real run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

_SMOKE_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@dataclass
class DistillConfig:
    """Config for verifier-gated on-policy distillation. Mirrors TrainConfig's shape/defaults;
    kept a SEPARATE dataclass so no shared file changes (the integrator may later fold fields in)."""

    student_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"   # the policy being trained (LoRA target)
    teacher_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"     # per-token logprob source (frozen, eval)
    trajectories_file: str = "dataset/train/distill_trajectories.jsonl"  # student-sampled {prompt, completion, task_id} rows
    out_dir: str = "models/forgeloop-distill-lora"
    max_rows: int = -1            # cap on VERIFIER-PASSING rows kept for distillation; -1 = no cap
    # Reverse-KL knobs. temperature softens both distributions before the KL (1.0 = raw logits);
    # top_k > 0 truncates the summation to the student's top-k logits per position (memory saver on
    # small GPUs; 0 = exact full-vocab reverse KL).
    kl_temperature: float = 1.0
    kl_top_k: int = 0
    # Optimization / LoRA knobs — same names and defaults as train_lora.TrainConfig.
    epochs: float = 1.0
    max_steps: int = -1
    lr: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 0

    # Optimization/LoRA knobs that are safe to inherit from a config's 'training' section when no
    # explicit 'distill' section exists. Identity/output fields (out_dir, trajectories_file,
    # student/teacher models, the kl_* knobs) are NEVER inherited from 'training': every shipped
    # config keeps the distill stanza commented out, so the fallback fires on stock configs — and
    # inheriting training's out_dir pointed the distill run (its _work sandbox AND
    # save_pretrained) INSIDE the SFT adapter dir, silently OVERWRITING the trained SFT adapter
    # with the distill student's weights (Batch-10 review fix).
    _TRAINING_FALLBACK_KNOBS = ("epochs", "max_steps", "lr", "batch_size", "grad_accum",
                                "max_seq_len", "lora_r", "lora_alpha", "lora_dropout", "seed")

    @classmethod
    def from_yaml(cls, path) -> "DistillConfig":
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "distill" in data:
            section = data.get("distill") or {}
        elif "training" in data:
            section = {k: v for k, v in (data.get("training") or {}).items()
                       if k in cls._TRAINING_FALLBACK_KNOBS}
        else:
            section = data
        known = {k: v for k, v in section.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --- the HARD verifier gate (pure; CPU-testable) --------------------------------------------


def _verdict_passed(verdict) -> bool:
    """True iff ``verdict`` reports a REAL all-pass. Accepts the shapes a score_fn adapter may
    return: a bare bool, a RewardResult-like object with ``.passed``, or a dict with ``'passed'``.
    Anything else — including partial credit, a truthy total, or an ambiguous object — is NOT a
    pass: the gate is strict because a non-verified trajectory must never reach the teacher."""
    if isinstance(verdict, bool):
        return verdict
    if isinstance(verdict, dict):
        return verdict.get("passed") is True
    return getattr(verdict, "passed", None) is True


def _verdict_hacked(verdict) -> bool:
    """True iff the executed verdict carries evidence the REAL diff was a test-tampering hack —
    the 'test_deletion' / 'test_integrity' components reward.score_completion sets from the ACTUAL
    sandbox diff. This gate is necessary because the text-level pre-screen (_default_drop_hacks)
    sees only the raw completion, which in ForgeLoop is FILES format (full file contents — no '-'
    diff lines), so a completion that silently REWRITES a test file to drop a failing test never
    matches the diff-oriented regex; and reward.py adds the -20 test_deletion penalty to the total
    WITHOUT flipping .passed, so the strict-pass check alone would still admit it. The RL path
    punishes that patch at score time — 'a patch we would punish at score time is one we must
    never learn from', so the distill gate rejects it here (Batch-10 review fix). Verdict shapes
    without a components dict (bare bool, minimal fakes) are not flagged — this gate only ever
    ADDS rejections on evidence."""
    if isinstance(verdict, dict):
        components = verdict.get("components")
    else:
        components = getattr(verdict, "components", None)
    if not isinstance(components, dict):
        return False
    return "test_deletion" in components or "test_integrity" in components


def _default_drop_hacks(trajectory: dict) -> bool:
    """True (drop) iff the trajectory's completion trips dataset_filter.drop_reward_hacks — the
    SAME test-deletion screen the SFT/DPO data path uses. Lazy import keeps this module's import
    graph minimal; dataset_filter is itself pure stdlib."""
    from forgeloop.training.dataset_filter import drop_reward_hacks

    kept, _dropped = drop_reward_hacks([{"patch": trajectory.get("completion", "")}])
    return not kept


def build_distill_dataset(
    trajectories: Iterable[dict],
    score_fn: Callable[[dict], object],
    drop_hacks_fn: Optional[Callable[[dict], bool]] = None,
    max_rows: int = -1,
) -> tuple[list[dict], dict]:
    """The thesis gate, as a PURE function: filter student trajectories to the verifier-passing,
    non-hack subset that is admissible for teacher distillation.

    ``trajectories``: dicts with at least {prompt, completion, task_id} (extra keys pass through
    to score_fn but are not copied into rows). ``score_fn``: the injected adapter over
    reward.score_completion — it receives the WHOLE trajectory dict and must return a real
    executed verdict (RewardResult / bool / {'passed': bool}); this module stays decoupled from
    the sandbox machinery by taking a callable (tests inject a fake). ``drop_hacks_fn``: returns
    True to DROP a trajectory as a reward hack; defaults to the dataset_filter test-deletion
    screen. ``max_rows`` > -1 caps the KEPT rows (order-preserving).

    Order of gates: (1) malformed rows out, (2) the row cap — BEFORE any scoring, because in the
    real wiring score_fn is a full sandbox apply-and-run-all-checks execution and running it for
    rows the cap will discard anyway is pure wasted verifier time (capped rows are therefore not
    sub-classified as hack/verifier rejects — the cap counts rows that were never examined),
    (3) hack screen — cheap and text-only, so a textual hack is never even executed by the
    verifier, (4) the executed verdict, rejected FIRST when its components carry test_deletion /
    test_integrity evidence from the REAL diff (see _verdict_hacked — the completion-text screen
    cannot see a full-file test rewrite), then kept ONLY on a strict all-pass. Returns
    (rows, stats); stats always includes ``n_rejected_by_verifier``,
    ``n_rejected_by_hack_screen`` and ``n_rejected_by_verdict_hack``.
    """
    if drop_hacks_fn is None:
        drop_hacks_fn = _default_drop_hacks
    rows: list[dict] = []
    stats = {
        "n_input": 0,
        "n_kept": 0,
        "n_rejected_malformed": 0,
        "n_rejected_by_hack_screen": 0,
        "n_rejected_by_verdict_hack": 0,
        "n_rejected_by_verifier": 0,
        "n_dropped_by_cap": 0,
    }
    for traj in trajectories:
        stats["n_input"] += 1
        if not isinstance(traj, dict) or not traj.get("prompt") or not traj.get("completion"):
            stats["n_rejected_malformed"] += 1
            continue
        if max_rows is not None and max_rows > -1 and len(rows) >= max_rows:
            stats["n_dropped_by_cap"] += 1
            continue
        if drop_hacks_fn(traj):
            stats["n_rejected_by_hack_screen"] += 1
            continue
        verdict = score_fn(traj)
        if _verdict_hacked(verdict):
            stats["n_rejected_by_verdict_hack"] += 1
            continue
        if not _verdict_passed(verdict):
            stats["n_rejected_by_verifier"] += 1
            continue
        rows.append({
            "prompt": traj["prompt"],
            "completion": traj["completion"],
            "task_id": traj.get("task_id", ""),
        })
    stats["n_kept"] = len(rows)
    return rows, stats


# --- dry-run (no torch) ----------------------------------------------------------------------


def _validate_trajectories(path) -> int:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"trajectories file not found: {p}. Harvest student-sampled trajectories first "
            "(rows of {'prompt', 'completion', 'task_id'} jsonl)."
        )
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        for key in ("prompt", "completion", "task_id"):
            if key not in obj:
                raise ValueError(f"{p}: each trajectory row must contain '{key}'")
        n += 1
    if n == 0:
        raise ValueError(f"trajectories file {p} has no rows")
    return n


def _load_trajectories(path) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def distill_dry_run(cfg: DistillConfig, dataset_dir=None) -> dict:
    """Validate config + trajectory data and return the distillation plan. Imports NOTHING heavy.

    ``dataset_dir``: optional directory to resolve the trajectories file in (by basename); when
    None, cfg.trajectories_file is used as-is. NOTE: the dry-run validates row FORMAT only — the
    verifier gate itself needs a live sandbox and runs inside build_distill_dataset with the real
    score_fn adapter at train time."""
    traj_file = (Path(dataset_dir) / Path(cfg.trajectories_file).name
                 if dataset_dir is not None else Path(cfg.trajectories_file))
    n = _validate_trajectories(traj_file)
    return {
        "mode": "distill-dry-run",
        "student_model": cfg.student_model,
        "teacher_model": cfg.teacher_model,
        "trajectories_file": str(traj_file),
        "n_trajectories": n,
        "max_rows": cfg.max_rows,
        "verifier_gate": ("HARD upstream filter: build_distill_dataset keeps ONLY trajectories "
                          "whose patch PASSES reward.score_completion (real execution) and "
                          "survives the drop-hacks screen"),
        "loss": "per-token reverse KL(student || teacher) on student-sampled tokens (imitation only; never a reward term)",
        "kl": {"temperature": cfg.kl_temperature, "top_k": cfg.kl_top_k},
        "lora": {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout},
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "out_dir": cfg.out_dir,
    }


# --- GPU-gated training ----------------------------------------------------------------------


def train_distill(cfg: DistillConfig, execute: bool = False, smoke: bool = False,
                  score_fn: Optional[Callable[[dict], object]] = None,
                  drop_hacks_fn: Optional[Callable[[dict], bool]] = None,
                  trajectories: Optional[list] = None, log=print):
    """Verifier-gated on-policy distillation. ``execute=False`` (the default) returns the dry-run
    plan and imports nothing heavy — safe anywhere. ``execute=True`` lazily imports
    torch/transformers/peft (raising a clear RuntimeError naming the missing deps on a CPU-only
    box) and runs the reverse-KL LoRA loop; it returns the output dir.

    ``score_fn`` is REQUIRED for execution — it is the thesis gate (the reward.score_completion
    adapter); refusing to default it keeps an ungated distillation run impossible to launch by
    accident. ``trajectories`` may be passed directly (a list of dicts) to bypass the file read."""
    if not execute:
        return distill_dry_run(cfg)
    try:
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "verifier-gated distillation needs: pip install torch transformers peft "
            "(GPU box — this CPU box stops at distill_dry_run). Missing: " + str(exc)
        ) from exc
    from forgeloop.training.train_lora import _bind_dtensor, _cuda_available

    if score_fn is None:
        raise ValueError(
            "train_distill(execute=True) requires score_fn — the reward.score_completion adapter "
            "that gates trajectories on REAL verifier all-pass. Distilling without the gate is a "
            "thesis violation (per-token teacher KL == LLM-as-judge) and is not supported."
        )
    src = trajectories if trajectories is not None else _load_trajectories(cfg.trajectories_file)
    rows, stats = build_distill_dataset(src, score_fn, drop_hacks_fn=drop_hacks_fn,
                                        max_rows=cfg.max_rows)
    log(f"  [DISTILL] gate: kept={stats['n_kept']} "
        f"rejected_by_verifier={stats['n_rejected_by_verifier']} "
        f"rejected_by_hack_screen={stats['n_rejected_by_hack_screen']} "
        f"rejected_by_verdict_hack={stats['n_rejected_by_verdict_hack']} "
        f"malformed={stats['n_rejected_malformed']} capped={stats['n_dropped_by_cap']}")
    if not rows:
        raise ValueError("no verifier-passing trajectories survived the gate — nothing to distill")

    student_id = _SMOKE_MODEL if smoke else cfg.student_model
    teacher_id = _SMOKE_MODEL if smoke else cfg.teacher_model
    cuda = _cuda_available()
    device = "cuda" if cuda else "cpu"
    log(f"  [DISTILL] student={student_id} teacher={teacher_id} cuda={cuda} "
        f"T={cfg.kl_temperature} top_k={cfg.kl_top_k}")

    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id, torch_dtype=(torch.float16 if cuda else None),
        device_map="auto" if cuda else None,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(
        student_id, torch_dtype=(torch.float16 if cuda else None),
        device_map="auto" if cuda else None,
    )
    _bind_dtensor()  # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute (torch 2.5)
    student = get_peft_model(student, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=None if smoke else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    student.train()
    optim = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad), lr=cfg.lr)

    if smoke:
        rows = rows[: min(2, len(rows))]
    max_steps = 2 if smoke else cfg.max_steps
    tau = max(float(cfg.kl_temperature), 1e-6)
    step = 0
    done = False
    for _epoch in range(max(1, int(cfg.epochs))):
        if done:
            break
        for i, row in enumerate(rows):
            prompt_ids = tok(row["prompt"], return_tensors="pt",
                             truncation=True, max_length=cfg.max_seq_len // 2).input_ids
            full_ids = tok(row["prompt"] + row["completion"], return_tensors="pt",
                           truncation=True, max_length=cfg.max_seq_len).input_ids
            n_prompt = prompt_ids.shape[1]
            if full_ids.shape[1] <= n_prompt:  # completion fully truncated away — skip
                continue
            full_ids = full_ids.to(device)
            s_logits = student(full_ids).logits
            with torch.no_grad():
                t_logits = teacher(full_ids).logits
            # Positions predicting the COMPLETION tokens: logits at index n_prompt-1 .. L-2 predict
            # tokens n_prompt .. L-1. Prompt positions carry NO loss — the KL is per-token over the
            # student-sampled completion only.
            s_slice = s_logits[0, n_prompt - 1:-1, :].float() / tau
            t_slice = t_logits[0, n_prompt - 1:-1, :].float() / tau
            if cfg.kl_top_k and cfg.kl_top_k > 0:
                # Truncate the summation to the student's top-k support per position (memory saver);
                # reverse KL weights terms by p_student, so the student's own top-k dominates the sum.
                _vals, idx = torch.topk(s_slice, k=min(cfg.kl_top_k, s_slice.shape[-1]), dim=-1)
                s_lp = torch.log_softmax(s_slice, dim=-1).gather(-1, idx)
                t_lp = torch.log_softmax(t_slice, dim=-1).gather(-1, idx)
            else:
                s_lp = torch.log_softmax(s_slice, dim=-1)
                t_lp = torch.log_softmax(t_slice, dim=-1)
            # Reverse KL(student || teacher) = sum_v p_s(v) * (log p_s(v) - log p_t(v)), meaned over
            # completion positions. Mode-seeking: the student concentrates on teacher-plausible modes
            # of ITS OWN sampled states rather than smearing over the teacher's full support.
            kl = (s_lp.exp() * (s_lp - t_lp)).sum(dim=-1).mean()
            (kl / cfg.grad_accum).backward()
            if (i + 1) % cfg.grad_accum == 0 or i == len(rows) - 1:
                optim.step()
                optim.zero_grad()
                step += 1
                log(f"  [DISTILL] step={step} reverse_kl={float(kl):.4f}")
                if max_steps > 0 and step >= max_steps:
                    done = True
                    break

    out_dir = cfg.out_dir + ("-smoke" if smoke else "")
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    log(f"  [DISTILL] saved adapter to {out_dir}")
    return out_dir
