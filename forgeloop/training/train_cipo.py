"""CIPO correction-RL trainer — repair a broken patch, reward = reality (arxiv 2605.14539).

Mirrors forgeloop/training/train_grpo.py structurally: heavy deps imported lazily, the FSDPModule +
DTensor shims, `_supported(...)` kwarg filtering, and the same clear RuntimeError when the installed
`trl` predates `GRPOTrainer` (needs trl>=0.14 on the GPU box). The DIFFERENCE from plain GRPO is the
reward:

  1. build correction prompts from the harvested repair.jsonl (each = a REAL failed patch + REAL
     verifier tool output), reusing forgeloop.training.correction.build_correction_prompts;
  2. for each sampled REPAIR completion, score it against the REAL verifier over the rl-task's
     prepared sandbox (reward.score_completion — apply patch, run checks, scalar);
  3. subtract a REGRESSION PENALTY: penalty * (# checks the broken/baseline patch was PASSING that
     the repair now FAILS). The baseline per-check vector is the broken patch executed for real.

No model scores anything — every reward number comes from what actually executed. CIPO is opt-in and
OFF by default; it never runs on the smoke path's reward beyond proving the loop end to end.

Heavy deps are imported lazily. On Windows, run through the ML shim so torch loads first:
    python scripts/forgeloop_ml.py train --cipo --rl-task <task>.yaml --smoke
"""
from __future__ import annotations

from pathlib import Path

from forgeloop.training.correction import correction_dry_run, regression_penalty
from forgeloop.training.train_lora import (_SMOKE_MODEL, TrainConfig, _bind_dtensor,
                                           _cuda_available, _supported)


def cipo_dry_run(cfg: TrainConfig, task_file) -> dict:
    """Validate the correction data + RL task + config (no torch). The reward is the real verifier."""
    return correction_dry_run(cfg, task_file=task_file)


def _baseline_per_check(task, broken_patch: str, sandbox, weights):
    """Execute the broken/baseline patch for real and return its per_check vector (the CIPO anchor).

    The regression penalty is measured against THIS — the checks the broken patch was actually
    passing when executed. `broken_patch` is a harvested coder completion (the same text the reward
    path scores), so score_completion parses + applies it and runs the real verifier; we keep only
    its executed per_check. If there is no baseline text, there is nothing to regress from -> empty
    vector (regression_penalty over an empty baseline is 0)."""
    if not (broken_patch or "").strip():
        return []
    from forgeloop.training.reward import score_completion

    res = score_completion(task, broken_patch, sandbox, weights)
    return list(getattr(res, "per_check", []))


def train_cipo(cfg: TrainConfig, task_file, smoke: bool = False, log=print) -> str:
    """CIPO-train a LoRA: sample repairs, reward = real verifier MINUS regression penalty.

    Returns the output dir. Raises a clear RuntimeError if trl lacks GRPOTrainer (needs trl>=0.14)."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # trl >=1.x imports FSDPModule (added in torch 2.6); shim it for older torch.
        import torch.distributed.fsdp as _fsdp

        if not hasattr(_fsdp, "FSDPModule"):
            class _FSDPModuleShim:  # noqa: N801 - stand-in for a symbol we don't use
                pass

            _fsdp.FSDPModule = _FSDPModuleShim
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "CIPO (correction-RL) needs: pip install torch transformers peft trl datasets. "
            "GRPOConfig/GRPOTrainer live in trl>=0.14 (the CPU-box trl 0.12.2 has neither). "
            "Missing: " + str(exc)
        ) from exc

    from forgeloop.agents.context import build_context
    from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
    from forgeloop.schemas.task import Task
    from forgeloop.training.correction import build_correction_prompts
    from forgeloop.training.reward import TaskReward, score_completion

    task = Task.from_yaml(task_file)
    if not task.verifier.checks:
        raise ValueError(f"RL task '{task.task_id}' has no verifier checks to reward against")

    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    penalty = getattr(cfg, "regression_penalty", 4.0)
    corrections = build_correction_prompts(repair_file=getattr(cfg, "correction_file", None))
    log(f"  [CIPO] base_model={base_model} cuda={cuda} task={task.task_id} "
        f"G={cfg.num_generations} corrections={len(corrections)} reg_penalty={penalty}")

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=(torch.float16 if cuda else None),
        device_map="auto" if cuda else None,
    )
    _bind_dtensor()  # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute (torch 2.5)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=None if smoke else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    # Verifier-grounded reward over a prepared sandbox for the rl-task.
    reward = TaskReward(task, Path(cfg.cipo_out_dir) / "_work")
    reward.weights.dense = cfg.dense_reward

    # The baseline the repair must not regress from: the broken patch (or the task's canonical broken
    # start) executed for real over this sandbox. Computed ONCE up front; its passing checks anchor
    # the regression penalty. When there is a harvested correction for THIS task, use its broken
    # patch; otherwise the anchor is the empty vector (no baseline to regress from).
    broken_patch = ""
    for c in corrections:
        if c.get("task_id") == task.task_id and c.get("broken_patch"):
            broken_patch = c["broken_patch"]
            break
    baseline_per_check = _baseline_per_check(task, broken_patch, reward.sandbox, reward.weights)

    # The correction prompt: reuse the coder framing so the policy produces a full-file repair the
    # reward path can parse + apply. (The harvested repair.jsonl framing is used at DATA level in
    # build_correction_prompts; the ONLINE prompt here must be a coder prompt the sandbox can score.)
    context = build_context(reward.sandbox, task)
    user = build_coder_user(task, context, [])
    if getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"<|system|>\n{CODER_SYSTEM}\n<|user|>\n{user}\n<|assistant|>\n"

    def correction_reward(completions, **kwargs):
        """The CIPO reward: score each repair with the REAL verifier, then subtract the regression
        penalty vs the baseline (broken patch) executed per_check. reward = reality, never rewards
        breaking a check the baseline was passing."""
        texts = [c if isinstance(c, str) else (c[-1].get("content", "") if c else "")
                 for c in completions]
        out: list[float] = []
        for t in texts:
            res = score_completion(reward.task, t, reward.sandbox, reward.weights)
            total = float(res.total)
            total -= regression_penalty(baseline_per_check, getattr(res, "per_check", []), penalty)
            out.append(total)
        return out

    correction_reward.__name__ = "correction_reward"

    n_prompts = cfg.num_generations * (1 if smoke else 8)
    ds = Dataset.from_list([{"prompt": prompt}] * n_prompts)

    out_dir = cfg.cipo_out_dir + ("-smoke" if smoke else "")
    config_kwargs = dict(
        output_dir=out_dir,
        per_device_train_batch_size=cfg.num_generations,  # must be a multiple of num_generations
        gradient_accumulation_steps=1,
        learning_rate=cfg.lr,
        num_train_epochs=1,
        max_steps=2 if smoke else cfg.max_steps,
        logging_steps=1,
        save_strategy="no" if smoke else "epoch",
        report_to=[],
        seed=cfg.seed,
        use_cpu=not cuda,
        no_cuda=not cuda,
        bf16=False,
        fp16=cuda and not smoke,
        num_generations=cfg.num_generations,
        max_completion_length=64 if smoke else 320,
        max_prompt_length=cfg.max_seq_len,
        temperature=1.0,
    )
    # vLLM-backed generation (opt-in, never on smoke; Linux+CUDA only). Unknown keys are dropped by
    # _supported() on older trl, so this stays safe everywhere. Mirrors train_grpo.
    if cfg.use_vllm and not smoke:
        config_kwargs["use_vllm"] = True
        config_kwargs["vllm_mode"] = cfg.vllm_mode
        config_kwargs["vllm_gpu_memory_utilization"] = cfg.vllm_gpu_memory_utilization
    args = GRPOConfig(**_supported(GRPOConfig.__init__, config_kwargs))
    trainer = GRPOTrainer(**_supported(GRPOTrainer.__init__, dict(
        model=model, reward_funcs=[correction_reward], args=args, train_dataset=ds,
        processing_class=tok,
    )))
    try:
        trainer.train()
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
    finally:
        reward.close()
    log(f"  [CIPO] saved adapter to {out_dir}")
    return out_dir
