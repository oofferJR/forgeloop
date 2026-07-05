"""GRPO RL trainer — optimize the policy against the verifier-grounded reward (**reward = reality**).

For each prompt the model samples G completions; each is scored by APPLYING it and running the real
verifier (forgeloop/training/reward.py), then GRPO does a relative-advantage update. The model is
optimized to produce patches that actually pass — not patches a judge model likes.

Heavy deps are imported lazily. On Windows, run through the ML shim so torch loads first:
    .venv/Scripts/python.exe scripts/forgeloop_ml.py train --grpo --rl-task <task>.yaml --smoke
"""
from __future__ import annotations

from pathlib import Path

from forgeloop.training.train_lora import (_SMOKE_MODEL, TrainConfig, _bind_dtensor,
                                           _cuda_available, _supported)


def grpo_dry_run(cfg: TrainConfig, task_file) -> dict:
    """Validate the RL task + config (no torch). The reward is the real verifier."""
    from forgeloop.schemas.task import Task
    from forgeloop.training import compact_filter, dapo, resample

    task = Task.from_yaml(task_file)
    if not task.verifier.checks:
        raise ValueError(f"RL task '{task.task_id}' has no verifier checks to reward against")
    # Merge the DeepSWE (compact_filter) and DAPO passthrough knob sets — both default {} when unset,
    # and both are filtered by _supported() on the trainer, so they compose without clobbering.
    _passthrough = dict(compact_filter.deepswe_grpo_kwargs(cfg))
    _passthrough.update(dapo.dapo_grpo_kwargs(cfg))
    # Batch-9 Upgrade 3: DAPO dynamic-sampling knobs — merged last so a dynamic-sampling value wins on
    # any key overlap; {} when unset, and _supported drops unknowns on old trl.
    _passthrough.update(resample.dapo_dynamic_sampling_kwargs(cfg))
    return {
        "mode": "grpo-dry-run",
        "base_model": cfg.base_model,
        "rl_task": task.task_id,
        "checks": list(task.verifier.checks),
        "num_generations": cfg.num_generations,
        "reward": "verifier-grounded (apply patch -> run checks -> scalar; training/reward.py)",
        "vllm": bool(cfg.use_vllm),
        "compact_filter": bool(cfg.compact_filter),
        "mask_timeout": bool(cfg.mask_timeout),
        "mask_truncated": bool(cfg.mask_truncated),
        # Batch-6 Upgrade 1/2 report-only flags — all OFF by default, so the plan is unchanged unless
        # explicitly enabled in the config.
        "efficiency_reward": bool(getattr(cfg, "efficiency_reward", False)),
        "soft_overlong": bool(getattr(cfg, "soft_overlong", False)),
        "dynamic_sampling": bool(getattr(cfg, "dynamic_sampling", False)),
        # Batch-9 Upgrade 3/4 report-only flags — OFF by default, so the plan is unchanged unless enabled.
        "dynamic_resample": bool(getattr(cfg, "dynamic_resample", False)),
        "max_resample_frac": float(getattr(cfg, "max_resample_frac", 0.5)),
        "difficulty_advantage": bool(getattr(cfg, "difficulty_advantage", False)),
        "difficulty_alpha": float(getattr(cfg, "difficulty_alpha", 1.0)),
        "deepswe_grpo_kwargs": compact_filter.deepswe_grpo_kwargs(cfg),
        "dapo_grpo_kwargs": dapo.dapo_grpo_kwargs(cfg),
        "dapo_dynamic_sampling_kwargs": resample.dapo_dynamic_sampling_kwargs(cfg),
        "out_dir": cfg.grpo_out_dir,
    }


def train_grpo(cfg: TrainConfig, task_file, smoke: bool = False, log=print) -> str:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # trl >=1.x imports FSDPModule (added in torch 2.6); shim it for older torch.
        import torch.distributed.fsdp as _fsdp

        if not hasattr(_fsdp, "FSDPModule"):
            class _FSDPModuleShim:  # noqa: N801
                pass

            _fsdp.FSDPModule = _FSDPModuleShim
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GRPO needs: pip install torch transformers peft trl datasets. Missing: " + str(exc)
        ) from exc

    from forgeloop.agents.context import build_context
    from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
    from forgeloop.schemas.task import Task
    from forgeloop.training import advantage, compact_filter, dapo, resample, reward_efficiency
    from forgeloop.training.reward import TaskReward, score_completion

    task = Task.from_yaml(task_file)
    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    log(f"  [GRPO] base_model={base_model} cuda={cuda} task={task.task_id} G={cfg.num_generations}")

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

    # Build the task prompt and a verifier-grounded reward over a prepared sandbox.
    reward = TaskReward(task, Path(cfg.grpo_out_dir) / "_work")
    reward.weights.dense = cfg.dense_reward
    # Batch-6 Upgrade 1: correctness-gated efficiency reward (OFF unless cfg.efficiency_reward).
    reward.weights.efficiency = getattr(cfg, "efficiency_reward", False)
    reward.weights.efficiency_cap = getattr(cfg, "efficiency_cap", 1.5)
    # Batch-9 Upgrade 2: executed step/stage credit (OFF unless cfg.stage_credit). Needs no group data,
    # so it folds in inside score_completion per-completion — no two-pass change required here.
    reward.weights.stage_credit = getattr(cfg, "stage_credit", False)
    context = build_context(reward.sandbox, task)
    user = build_coder_user(task, context, [])
    if getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"<|system|>\n{CODER_SYSTEM}\n<|user|>\n{user}\n<|assistant|>\n"

    # The char/token generation budget used for GRPOConfig below; also the truncation proxy for
    # compact filtering. Keep this in sync with config_kwargs['max_completion_length'].
    max_completion_length = 64 if smoke else 320

    def _compact_apply(texts, results, totals):
        """DeepSWE compact filtering (OFF by default). Mask budget-truncated / timeout trajectories
        so they contribute ~0 gradient (unmasked-mean reward => ~0 mean-centered advantage). Strictly
        additive: with cfg.compact_filter False this is never called and `totals` is returned as-is."""
        masks = [compact_filter.should_mask(
                    getattr(r, "failure_type", "none"), t, max_completion_length,
                    mask_timeout=cfg.mask_timeout, mask_truncated=cfg.mask_truncated)[0]
                 for t, r in zip(texts, results)]
        return compact_filter.apply_compact_filter(totals, masks)

    def _shape(texts, results, totals):
        """Apply the OFF-by-default reward-vector shaping, in order: (1) DeepSWE compact-filter mask,
        (2) DAPO soft-overlong length penalty, (3) DAPO dynamic-sampling report, (4) DAPO dynamic-
        resample report, (5) difficulty-normalized advantage. Each stage is guarded by its own flag, so
        with all five off `totals` is returned byte-identical. reward = reality: none of these SCORE
        correctness — they only mask/penalize on executed failure_type + length, the reports are
        log-only, and the difficulty rescale is an ORDER-PRESERVING magnitude scale keyed on the group's
        MEASURED all-pass rate (it can never reorder a fully-correct patch below an incorrect one)."""
        if cfg.compact_filter:
            totals = _compact_apply(texts, results, totals)
        # DAPO soft-overlong: subtract a bounded graded penalty as a completion APPROACHES the token
        # budget (char-proxy). Applied to the FINAL vector; weight kept strictly below the
        # all_pass/minimal bonus so it can never flip a correct patch below an incorrect one.
        if getattr(cfg, "soft_overlong", False):
            totals = dapo.apply_soft_overlong(
                totals, texts, max_completion_length,
                getattr(cfg, "soft_overlong_cache_len", 64),
                getattr(cfg, "soft_overlong_weight", 0.5))
        # DAPO dynamic-sampling: REPORT-ONLY advantage-collapse detection (a CPU trainer cannot
        # resample). Never mutates the reward — just logs how flat this group's rewards are.
        if getattr(cfg, "dynamic_sampling", False):
            # `totals and ...` guards the empty-vector case: is_degenerate_group([]) is True (no
            # spread to learn from), but max([])/min([]) would raise — an empty group is never
            # produced by the real trainer, so we simply skip the report for it.
            if totals and dapo.is_degenerate_group(totals):
                log(f"  [GRPO] dynamic-sampling: advantage-collapsed group "
                    f"(rewards span {max(totals) - min(totals):.4g}) — resample on the GPU box")
        # Batch-9 Upgrade 3: DAPO dynamic RESAMPLING — REPORT-ONLY on CPU. The reward func sees one
        # group's reward vector per call, so treat `totals` as a single-group batch [totals] and log the
        # bounded plan (which prompts to re-draw, capped at max_resample_frac). The trl>=0.14 GPU-box
        # trainer consumes dapo_dynamic_sampling_kwargs and executes the actual re-draw; here we never
        # mutate `totals`. Guarded by `totals` so an empty vector is skipped.
        #
        # NOTE (per-group flooring): under the per-group reward-func call pattern the batch is size 1
        # ([totals]), so budget = floor(max_resample_frac * 1) = 0 for any max_resample_frac < 1.0 — the
        # correct DAPO "never re-draw the whole batch" behavior. resample_plan therefore returns
        # resample==[] for the single-group call, so we key the log on `degenerate` (the collapse is
        # real and worth reporting) rather than `resample` (which needs a batch of >1 group to be
        # non-empty). The plan itself is unchanged and the reward vector is never mutated; the actual
        # re-draw is scheduled on the GPU box where the batch spans many groups.
        if getattr(cfg, "dynamic_resample", False) and totals:
            _plan = resample.resample_plan(
                [totals], max_resample_frac=getattr(cfg, "max_resample_frac", 0.5))
            if _plan["degenerate"]:
                log(f"  [GRPO] dynamic-resample: {_plan['degenerate_fraction']:.0%} of groups "
                    f"collapsed; plan re-draws {len(_plan['resample'])}/{_plan['n_groups']} "
                    f"(budget {_plan['budget']}) — re-draw on the GPU box")
        # Batch-9 Upgrade 4: difficulty-normalize the FINAL reward vector's WITHIN-GROUP spread by a
        # bounded factor from THIS group's measured empirical all-pass rate (harder group -> bigger
        # factor -> its rare success pulls a bigger gradient). Applied LAST, after every mask/penalty/
        # report, because it only rescales MAGNITUDE and PRESERVES the within-group ranking whatever
        # ordering the earlier stages left — so a fully-correct patch (the group max) can never be
        # reordered below an incorrect one. The pass-rate is real: the fraction of this group whose
        # patches actually passed end-to-end (RewardResult.passed). Kept AFTER the dynamic-sampling /
        # resample reports so those still describe the true pre-scaled spread (advantage-collapse is
        # scale-invariant: a zero-spread group stays zero-spread under any factor). Byte-identical off.
        if getattr(cfg, "difficulty_advantage", False):
            group_pass_rate = ((sum(1 for r in results if getattr(r, "passed", False)) / len(results))
                               if results else None)
            totals = advantage.difficulty_normalized(
                totals, group_pass_rate, alpha=getattr(cfg, "difficulty_alpha", 1.0))
        return totals

    def verifier_reward(completions, **kwargs):
        """The RL reward: apply each completion and run the real verifier -> scalar.

        Batch-2 P: when reward.weights.dense, do TWO passes over the group so dense credit is
        weighted by the EMPIRICAL per-check pass-rate measured across THIS group.
        Batch-6 Upgrade 1: when reward.weights.efficiency, the second pass also receives the group's
        ALL-PASS check-second totals so an all-pass patch earns a group-relative speed bonus.
        DeepSWE GRPO++ / DAPO: _shape() MASKS budget-truncated/timeout trajectories and applies the
        DAPO soft-overlong penalty + dynamic-sampling report on the FINAL reward vector (both branches;
        strictly additive — byte-identical when every flag is off)."""
        texts = [c if isinstance(c, str) else (c[-1].get("content", "") if c else "")
                 for c in completions]
        _two_pass = (getattr(reward.weights, "dense", False)
                     or getattr(reward.weights, "efficiency", False))
        if not _two_pass:
            results = [reward.score(t) for t in texts]  # RewardResults (not bare floats) so we have
            totals = [float(r.total) for r in results]  # failure_type for the compact-filter masks
            return _shape(texts, results, totals)
        first = [reward.score(t) for t in texts]  # pass 1: harvest executed per_check + durations
        # Dense: empirical per-check pass-rate across THIS group (only used when weights.dense).
        tallies: dict[str, list[int]] = {}
        for r in first:
            for cmd, ok in getattr(r, "per_check", []):
                agg = tallies.setdefault(cmd, [0, 0])  # [passed, total]
                agg[1] += 1
                if ok:
                    agg[0] += 1
        group_pass_rates = {cmd: (p / n if n else 0.0) for cmd, (p, n) in tallies.items()}
        # Efficiency: total REAL check-seconds for the ALL-PASS members of the group (only used when
        # weights.efficiency). None when efficiency is off, so pass 2 skips the efficiency term.
        group_durations = None
        if getattr(reward.weights, "efficiency", False):
            group_durations = [reward_efficiency.total_check_seconds(getattr(r, "check_durations", []))
                               for r in first if getattr(r, "passed", False)]
        second = [score_completion(reward.task, t, reward.sandbox, reward.weights,
                                   group_pass_rates=group_pass_rates,
                                   group_durations=group_durations)
                  for t in texts]  # pass 2 (RewardResults; carry failure_type for masks)
        totals = [float(r.total) for r in second]
        return _shape(texts, second, totals)

    verifier_reward.__name__ = "verifier_reward"

    n_prompts = cfg.num_generations * (1 if smoke else 8)
    ds = Dataset.from_list([{"prompt": prompt}] * n_prompts)

    out_dir = cfg.grpo_out_dir + ("-smoke" if smoke else "")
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
        max_completion_length=max_completion_length,
        max_prompt_length=cfg.max_seq_len,
        temperature=1.0,
    )
    # vLLM-backed generation (trl's first-class vLLM integration) makes online RL sampling practical.
    # Opt-in only, and never on the smoke path: vLLM needs Linux + `pip install vllm` (no Windows/CPU
    # wheel). Unknown keys are dropped by _supported() on older trl, so this stays safe everywhere.
    if cfg.use_vllm and not smoke:
        config_kwargs["use_vllm"] = True
        config_kwargs["vllm_mode"] = cfg.vllm_mode
        config_kwargs["vllm_gpu_memory_utilization"] = cfg.vllm_gpu_memory_utilization
    # DeepSWE GRPO++ passthrough knobs (loss_type/epsilon_high/scale_rewards/beta/
    # mask_truncated_completions) — only the SET ones, and never on the smoke path. _supported below
    # drops any the installed trl's GRPOConfig doesn't define, so an old trl silently ignores them.
    if not smoke:
        config_kwargs.update(compact_filter.deepswe_grpo_kwargs(cfg))
        # DAPO passthrough knobs (epsilon / epsilon_high — the asymmetric clip-higher). Same
        # discipline: only the SET ones, never on smoke, and _supported drops unknowns on old trl.
        # deepswe_grpo_kwargs may also set epsilon_high; dapo's value wins if both are configured.
        config_kwargs.update(dapo.dapo_grpo_kwargs(cfg))
        # Batch-9 Upgrade 3: DAPO dynamic-sampling passthrough. Merged last so a dynamic-sampling value
        # wins on any key overlap (e.g. num_generations); only SET knobs, never on smoke, and _supported
        # below drops any the installed trl's GRPOConfig doesn't define.
        config_kwargs.update(resample.dapo_dynamic_sampling_kwargs(cfg))
        # Batch-9 Upgrade 4: optional native difficulty/scale knob (scale_rewards). Only forwarded when
        # SET, never on smoke; _supported drops it on a trl whose GRPOConfig lacks it. The order-
        # preserving reward-vector rescale in _shape is the portable CPU path; this is its GPU-box native
        # complement. NOTE: compact_filter's grpo_scale_rewards also maps to scale_rewards; if BOTH are
        # set this assignment (later) wins — they are the SAME GRPOConfig field, so set only one.
        if getattr(cfg, "difficulty_scale_rewards", None) is not None:
            config_kwargs["scale_rewards"] = cfg.difficulty_scale_rewards
    args = GRPOConfig(**_supported(GRPOConfig.__init__, config_kwargs))
    trainer = GRPOTrainer(**_supported(GRPOTrainer.__init__, dict(
        model=model, reward_funcs=[verifier_reward], args=args, train_dataset=ds,
        processing_class=tok,
    )))
    try:
        trainer.train()
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
    finally:
        reward.close()
    log(f"  [GRPO] saved adapter to {out_dir}")
    return out_dir
