"""GRPO RL trainer — optimize the policy against the verifier-grounded reward (**reward = reality**).

For each prompt the model samples G completions; each is scored by APPLYING it and running the real
verifier (forgeloop/training/reward.py), then GRPO does a relative-advantage update. The model is
optimized to produce patches that actually pass — not patches a judge model likes.

Heavy deps are imported lazily. On Windows, run through the ML shim so torch loads first:
    .venv/Scripts/python.exe scripts/forgeloop_ml.py train --grpo --rl-task <task>.yaml --smoke
"""
from __future__ import annotations

import warnings
from pathlib import Path

from forgeloop.training.train_lora import (_SMOKE_MODEL, TrainConfig, _bind_dtensor,
                                           _cuda_available, _supported)


def _validate_loss_recipe(cfg: TrainConfig) -> None:
    """Batch-10 loss-recipe validation: single-owner guard + mutual-exclusion warnings. Pure python.

    (1) SINGLE-OWNER GUARD (raise): GRPOConfig.scale_rewards is owned by TWO TrainConfig knobs —
        grpo_scale_rewards (the DeepSWE/Dr.GRPO passthrough) and difficulty_scale_rewards (the
        Batch-9 native difficulty knob). The difficulty assignment lands LAST in the kwargs merge
        below, so if both are set it would silently OVERRIDE the explicit grpo_scale_rewards — a
        Dr.GRPO run could quietly lose its std-removal. Raising is safer than preferring either.
    (2) Dr.GRPO x difficulty_advantage (warn): grpo_scale_rewards=False removes GRPO's /std advantage
        scaling (Dr.GRPO arXiv:2503.20783) — combining it with the Batch-9 difficulty_advantage
        rescale double-counts group difficulty (both up-weight low-variance/hard groups).
    (3) GSPO pairing (warn): importance_sampling_level='sequence' (GSPO arXiv:2507.18071, trl>=0.20)
        must pair with loss_type='grpo' — per-token-summing loss types (dr_grpo/cispo/dapo/bnpo)
        mis-weight sequences under sequence-level IS (trl issue #3823).

    Called by grpo_dry_run and at the top of train_grpo (before any heavy import), so a conflicting
    config fails fast and identically on the CPU and GPU boxes. With none of the knobs set this is a
    no-op — byte-identical default behavior."""
    if (getattr(cfg, "grpo_scale_rewards", None) is not None
            and getattr(cfg, "difficulty_scale_rewards", None) is not None):
        raise ValueError(
            "GRPOConfig.scale_rewards has two owners set: grpo_scale_rewards="
            f"{cfg.grpo_scale_rewards!r} (DeepSWE/Dr.GRPO passthrough) AND difficulty_scale_rewards="
            f"{cfg.difficulty_scale_rewards!r} (Batch-9 difficulty knob). difficulty_scale_rewards "
            "is merged last and would silently override the explicit grpo_scale_rewards — set "
            "exactly ONE of the two knobs.")
    if (getattr(cfg, "grpo_scale_rewards", None) is False
            and getattr(cfg, "difficulty_advantage", False)):
        warnings.warn(
            "Dr.GRPO std-removal (grpo_scale_rewards=false) is combined with difficulty_advantage: "
            "both re-weight low-variance/hard groups, so the difficulty rescale double-counts. "
            "Consider disabling one of them.", stacklevel=2)
    if (getattr(cfg, "grpo_importance_sampling_level", None) == "sequence"
            and getattr(cfg, "grpo_loss_type", None) in ("dr_grpo", "cispo", "dapo", "bnpo")):
        warnings.warn(
            "GSPO (grpo_importance_sampling_level='sequence') is paired with grpo_loss_type="
            f"{cfg.grpo_loss_type!r}: per-token-summing loss types mis-weight sequences under "
            "sequence-level importance sampling (trl issue #3823). GSPO must pair with "
            "loss_type='grpo'.", stacklevel=2)
    # (4) Batch-11 QAE x difficulty_advantage (warn): both re-apportion within-group credit — QAE
    #     re-baselines it (zeroing the majority side of the quantile), difficulty_advantage rescales
    #     the whole spread by group hardness. Stacked, a hard group's rare success is boosted TWICE
    #     on two unstudied-together axes; the QAE paper evaluates the swap against the PLAIN mean
    #     baseline. A/B them separately.
    if getattr(cfg, "qae", False) and getattr(cfg, "difficulty_advantage", False):
        warnings.warn(
            "QAE (qae=true) is combined with difficulty_advantage: both re-apportion within-group "
            "credit (quantile re-baselining x hardness rescale) and the combination is unstudied. "
            "Prefer enabling one at a time and A/B-ing.", stacklevel=2)
    # (5) Batch-11 dense_calibration + verpo_bandwidth (raise): validate at config time so a typo'd
    #     mode or a degenerate KDE bandwidth fails in dry-run, before any rollout — not mid-training
    #     on the first FAILING completion. verpo.validate_calibration is the single owner of what's
    #     legal (reward._validate_shaping_anchor consults the same helper at scoring time).
    from forgeloop.training import verpo as _verpo
    _verpo.validate_calibration(getattr(cfg, "dense_calibration", "difficulty"),
                                getattr(cfg, "verpo_bandwidth", None))
    # (6) Batch-11 qae_k (raise): same config-time discipline — qae_report would raise the identical
    #     error, but only from inside the trainer's reward function, AFTER the first group's
    #     rollouts and sandboxed verifier runs. None is legal (the report falls back to K_DEFAULT).
    if getattr(cfg, "qae", False):
        from forgeloop.training import qae as _qae
        _k = getattr(cfg, "qae_k", None)
        if _k is not None:
            _qae.validate_k(_k)


def greso_select(cfg: TrainConfig, task_ids, history=None, seed=None):
    """Batch-10 GRESO pre-rollout selection (arXiv:2506.02177) — pure python, CPU-testable.

    Returns ``(kept, skipped, report, history)``. When ``cfg.greso`` is off (the default) this is a
    strict no-op: every task is kept, forgeloop.training.greso is never even imported, and the
    report is ``{"enabled": False}`` — byte-identical task selection. When on, the per-task
    zero-variance streak history is loaded from ``cfg.greso_state_path`` (when set and present, else
    a fresh one — or pass ``history`` explicitly) and greso.select_tasks partitions ``task_ids``
    with skip probability ``1 - greso_pe**z`` per task (exploration floor: greso_pe > 0, enforced by
    greso). Selection is report-only w.r.t. rewards; the caller records ONE post-rollout epoch
    verdict per run via ``history.record_epoch`` and persists ``history.to_dict()``. Multi-task
    drivers (curriculum loops / gpu_rl_pipeline) call this over their whole roster; train_grpo
    below calls it over its single task.

    Seed discipline (Batch-10 review fix): an EXPLICIT ``seed`` gives a fully deterministic draw
    (tests). With ``seed=None`` (the trainer path) the RNG is salted with the history's persistent
    draw counter mixed into ``cfg.seed`` — hash((cfg.seed, n_draws)), deterministic for ints — so
    every run draws a FRESH uniform. Reusing the raw cfg.seed each run replayed the IDENTICAL u
    forever: once a task's p_skip crossed that constant it was skipped deterministically on every
    run (and a skipped run records nothing, freezing z) — permanent abandonment, the exact thing
    the exploration floor forbids. The bumped counter is persisted even on a skipped run.

    State loading is fault-tolerant: a truncated/corrupt state file (e.g. a run killed mid-write)
    falls back to a fresh history with a loud warning — the history is a disposable efficiency
    hint and must never block training."""
    if not getattr(cfg, "greso", False):
        return list(task_ids), [], {"enabled": False}, history
    from forgeloop.training import greso  # lazy: only imported when the gate is on

    if history is None:
        import json as _json
        state_path = getattr(cfg, "greso_state_path", None)
        if state_path and Path(state_path).exists():
            try:
                history = greso.GresoHistory.from_dict(
                    _json.loads(Path(state_path).read_text(encoding="utf-8")))
            except (ValueError, OSError) as _exc:  # JSONDecodeError is a ValueError
                warnings.warn(
                    f"greso: state file {state_path} is unreadable ({_exc}); starting a fresh "
                    "history (the store is a disposable efficiency hint — it must never block "
                    "training).", stacklevel=2)
                history = greso.GresoHistory()
        else:
            history = greso.GresoHistory()
    if seed is None:
        # Per-run salt: hash of an int tuple is deterministic across processes (PYTHONHASHSEED
        # only randomizes str/bytes), so runs are reproducible given (cfg.seed, persisted counter)
        # yet each run draws independent randomness.
        seed = hash((int(getattr(cfg, "seed", 0)), history.bump_draws()))
    kept, skipped, report = greso.select_tasks(
        task_ids, history, p_e=getattr(cfg, "greso_pe", 0.9), seed=seed)
    report = dict(report)
    report["enabled"] = True
    return kept, skipped, report, history


def _greso_persist(cfg: TrainConfig, history, log=print) -> None:
    """Persist the GRESO history ATOMICALLY (tmp file + os.replace) — best-effort, never raising.

    Atomicity matters: the old in-place write_text could be interrupted (OOM-kill / power loss)
    leaving truncated JSON that poisoned every later startup. os.replace is atomic on POSIX and
    Windows, so the state file is always either the old snapshot or the new one. Failures are
    logged and swallowed: persistence must never mask a training error (and greso_select's loader
    tolerates a corrupt file anyway)."""
    if history is None or not getattr(cfg, "greso_state_path", None):
        return
    try:
        import json as _json
        import os as _os
        _sp = Path(cfg.greso_state_path)
        _sp.parent.mkdir(parents=True, exist_ok=True)
        _tmp = _sp.with_name(_sp.name + ".tmp")
        _tmp.write_text(_json.dumps(history.to_dict()), encoding="utf-8")
        _os.replace(_tmp, _sp)
        log(f"  [GRPO] greso: persisted task history to {_sp}")
    except OSError as _exc:  # noqa: BLE001 - persistence is best-effort
        log(f"  [GRPO] greso: could not persist history: {_exc}")


def grpo_dry_run(cfg: TrainConfig, task_file) -> dict:
    """Validate the RL task + config (no torch). The reward is the real verifier."""
    from forgeloop.schemas.task import Task
    from forgeloop.training import compact_filter, dapo, resample

    task = Task.from_yaml(task_file)
    if not task.verifier.checks:
        raise ValueError(f"RL task '{task.task_id}' has no verifier checks to reward against")
    # Batch-10: fail fast on a conflicting loss recipe (scale_rewards single-owner guard + GSPO/
    # Dr.GRPO pairing warnings) — same validation the real trainer runs.
    _validate_loss_recipe(cfg)
    # Merge the DeepSWE (compact_filter) and DAPO passthrough knob sets — both default {} when unset,
    # and both are filtered by _supported() on the trainer, so they compose without clobbering.
    _passthrough = dict(compact_filter.deepswe_grpo_kwargs(cfg))
    _passthrough.update(dapo.dapo_grpo_kwargs(cfg))
    # Batch-9 Upgrade 3: DAPO dynamic-sampling knobs — merged last so a dynamic-sampling value wins on
    # any key overlap; {} when unset, and _supported drops unknowns on old trl.
    _passthrough.update(resample.dapo_dynamic_sampling_kwargs(cfg))
    # Batch-10: IcePop passthrough knobs — gated on the master toggle; inert on every current trl
    # (no GRPOConfig defines icepop_*, so _supported drops them) but reported here honestly.
    _icepop_kwargs = {}
    if getattr(cfg, "icepop", False):
        from forgeloop.training import icepop
        _icepop_kwargs = icepop.icepop_grpo_kwargs(cfg)
    # Batch-11: QAE passthrough knobs — same gating + honesty as icepop (inert on every current trl).
    _qae_kwargs = {}
    if getattr(cfg, "qae", False):
        from forgeloop.training import qae
        _qae_kwargs = qae.qae_grpo_kwargs(cfg)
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
        # Batch-10 flags — all OFF by default, so the plan is unchanged unless enabled.
        "greso": bool(getattr(cfg, "greso", False)),
        "greso_pe": float(getattr(cfg, "greso_pe", 0.9)),
        "icepop": bool(getattr(cfg, "icepop", False)),
        "icepop_grpo_kwargs": _icepop_kwargs,
        # Batch-11 flags — all OFF/default, so the plan is unchanged unless enabled.
        "dense_calibration": str(getattr(cfg, "dense_calibration", "difficulty")),
        "qae": bool(getattr(cfg, "qae", False)),
        "qae_grpo_kwargs": _qae_kwargs,
        "shaping_audit": bool(getattr(cfg, "shaping_audit", False)),
        "deepswe_grpo_kwargs": compact_filter.deepswe_grpo_kwargs(cfg),
        "dapo_grpo_kwargs": dapo.dapo_grpo_kwargs(cfg),
        "dapo_dynamic_sampling_kwargs": resample.dapo_dynamic_sampling_kwargs(cfg),
        "out_dir": cfg.grpo_out_dir,
    }


def train_grpo(cfg: TrainConfig, task_file, smoke: bool = False, log=print) -> "str | None":
    """Run verifier-grounded GRPO; return the adapter output dir.

    Returns ``None`` (and trains/saves NOTHING) when the OFF-by-default GRESO gate draws a
    pre-rollout skip — callers must branch on it (cli.py reports trained:false/skipped:greso).
    Returning the out_dir on the skip path made pipelines load a missing or STALE adapter as if it
    were this run's output (Batch-10 review fix)."""
    # Batch-10: loss-recipe validation FIRST (pure python, before any heavy import) so a config
    # where two knobs own GRPOConfig.scale_rewards fails identically on the CPU and GPU boxes.
    _validate_loss_recipe(cfg)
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
    from forgeloop.training import (advantage, cancel_audit, compact_filter, dapo, qae, resample,
                                    reward_efficiency)
    from forgeloop.training.reward import TaskReward, score_completion

    task = Task.from_yaml(task_file)
    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    log(f"  [GRPO] base_model={base_model} cuda={cuda} task={task.task_id} G={cfg.num_generations}")

    # Batch-10 GRESO (OFF by default): PRE-rollout zero-variance skip over this trainer's task set —
    # a single task here (multi-task drivers call greso_select over their whole roster). If the
    # task's recorded streak of zero-variance groups draws a skip this run, honor it: don't roll
    # out at all (the whole point is not spending rollout compute on a predicted signal-less
    # update); the exploration floor guarantees a later run keeps it. Post-rollout, _shape collects
    # each group's collapse verdict and the finally block records ONE epoch entry into the history
    # (z counts consecutive zero-variance EPOCHS, never per-batch reward calls — Batch-10 review
    # fix), persisted atomically. Byte-identical when off: no import, no selection, no recording.
    _greso_history = None
    _greso_group_verdicts: list = []  # per-group collapse verdicts collected across this run
    if getattr(cfg, "greso", False):
        _g_kept, _g_skipped, _g_report, _greso_history = greso_select(cfg, [task.task_id])
        for _pt in _g_report["per_task"]:
            log(f"  [GRPO] greso: task={_pt['task_id']} z={_pt['z']} p_skip={_pt['p_skip']:.3f} "
                f"skipped={_pt['skipped']} (p_e={_g_report['p_e']})")
        if not _g_kept:
            log(f"  [GRPO] greso: skipping this rollout entirely (predicted zero-variance group; "
                f"exploration floor p_e={_g_report['p_e']} will revisit it)")
            # Persist the BUMPED draw counter even though nothing trains: without this, the next
            # run re-derives the SAME seed, draws the SAME u against the SAME frozen z, and the
            # task is skipped deterministically forever (Batch-10 review fix). Return None — NOT
            # the out_dir: nothing was trained or saved, and reporting the dir made downstream
            # consumers load a missing/stale adapter as this run's output.
            _greso_persist(cfg, _greso_history, log)
            return None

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
    # Batch-11: VeRPO density calibration of the dense weights (inert unless dense_reward — the
    # mode is only consulted inside score_completion's dense block). Default "difficulty" keeps the
    # Batch-2 weighting byte-identical.
    reward.weights.dense_calibration = getattr(cfg, "dense_calibration", "difficulty")
    reward.weights.verpo_bandwidth = getattr(cfg, "verpo_bandwidth", 0.1)
    reward.weights.verpo_delta = getattr(cfg, "verpo_delta", 0.25)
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
        # Batch-11 review fix: the cancellation audit must read the RAW verifier rewards, captured
        # BEFORE any shaping. compact_filter replaces every masked member's reward with the
        # identical unmasked mean — post-mask, two masked crossed completions always "tie", which
        # would systematically inflate cancel_suspect_fraction with pairs that carry ~0 gradient.
        _audit_totals = list(totals) if getattr(cfg, "shaping_audit", False) else None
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
        # Batch-11 QAE: REPORT-ONLY on CPU (a baseline swap is invisible to reward shaping — trl
        # re-centers on the mean downstream, and adding a per-group constant changes nothing). Log
        # how differently the quantile baseline would credit THIS group: members zeroed (gradient
        # the mean baseline sprays that QAE gates off), members sign-flipped, and the regime. The
        # actual swap is the future GPU-side trainer patch behind the inert qae_* passthrough.
        # Never mutates `totals`; byte-identical off.
        if getattr(cfg, "qae", False) and totals:
            # `is None` (not `or`): a configured qae_k of 0.0 must reach validate_k's fail-fast
            # ValueError (config bug), never be silently rewritten to the default — especially
            # since qae_grpo_kwargs would still forward the raw 0.0 to the GPU passthrough, making
            # the logged report and the configured trainer describe two different quantiles.
            _k = getattr(cfg, "qae_k", None)
            _q = qae.qae_report(totals, k=qae.K_DEFAULT if _k is None else _k)
            log(f"  [GRPO] qae: regime={_q['regime']} baseline={_q['baseline']:.4g} "
                f"zeroed={_q['n_zeroed']}/{_q['n_members']} sign_flips={_q['n_sign_flips']} "
                f"(k={_q['k']}) — baseline swap applies on the GPU box")
        # Batch-11 gradient-cancellation audit (arXiv:2605.02944): REPORT-ONLY count of this group's
        # conflicting-partial-solution pairs (A passes x/fails y, B the reverse) and how many sit at
        # a reward TIE — equal mean-centered advantage in conflicting directions is the paper's
        # cancellation signature. Runs on _audit_totals, the PRE-shaping snapshot (see above) — the
        # signature lives in the raw verifier rewards, not in mask/penalty artifacts. A persistently
        # high suspect fraction is the cue to lean on the binary anchor / calibrated dense mode.
        # Never mutates `totals`; byte-identical off.
        if _audit_totals is not None and results:
            _pcs = [getattr(r, "per_check", []) for r in results]
            _c = cancel_audit.cancellation_report(_pcs, _audit_totals)
            if _c["n_crossed"]:
                log(f"  [GRPO] shaping-audit: crossed pairs {_c['n_crossed']}/{_c['n_pairs']} "
                    f"({_c['crossed_fraction']:.0%}), cancellation-suspect ties "
                    f"{_c['n_cancel_suspect']} ({_c['cancel_suspect_fraction']:.0%})")
        # Batch-10 GRESO: POST-rollout, COLLECT this group's collapse verdict (the verdict source
        # is dapo.is_degenerate_group — the same single owner the dynamic-sampling report above
        # uses). _shape fires once per training batch, i.e. MANY times per run for this one task,
        # while the GRESO spec's z counts consecutive zero-variance EPOCHS — so we never record
        # here; the finally block reduces these verdicts to ONE record_epoch call per run
        # (Batch-10 review fix: per-call recording inflated z by ~the batch count in a single run,
        # over-skipping ~6x and feeding the permanent-abandonment threshold). Collecting never
        # mutates `totals`. Guarded on the history object, which exists only when cfg.greso —
        # byte-identical off.
        if _greso_history is not None and totals:
            _greso_group_verdicts.append(dapo.is_degenerate_group(totals))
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
        # complement. NOTE: compact_filter's grpo_scale_rewards also maps to scale_rewards; setting BOTH
        # is a config bug caught by _validate_loss_recipe at the top of this function (raises), so this
        # later assignment can never silently override an explicitly-set grpo_scale_rewards.
        if getattr(cfg, "difficulty_scale_rewards", None) is not None:
            config_kwargs["scale_rewards"] = cfg.difficulty_scale_rewards
        # Batch-10 IcePop: forward the icepop_* knobs ONLY when the master gate is on. INERT today by
        # construction — no released GRPOConfig defines icepop_* kwargs, so _supported below always
        # drops them (verified against this box's trl 0.12.2 in tests/test_loss_recipes.py); they name
        # the config surface for the future GPU-side loss patch. REPORT HOOK (GPU box, report-only):
        # when the trainer exposes per-token logprobs from BOTH engines (trainer recompute + vLLM
        # rollout), log
        #     icepop.icepop_report(lp_train, lp_infer, beta=cfg.icepop_beta or 2.0)["masked_fraction"]
        # per step as the train/infer-mismatch gauge — a climb means the rollout engine's distribution
        # is drifting from the trainer (stale weights / dtype skew / kernel divergence). We deliberately
        # do NOT fake a GRPOTrainer loss patch here: trl 0.12.2 has no GRPOTrainer to patch, so the
        # icepop_mask multipliers are consumed on the GPU box later.
        if getattr(cfg, "icepop", False):
            from forgeloop.training import icepop
            config_kwargs.update(icepop.icepop_grpo_kwargs(cfg))
        # Batch-11 QAE: forward the qae_* knobs ONLY when the master gate is on. Same inert-by-
        # construction contract as icepop above — no released GRPOConfig defines qae_*, so
        # _supported always drops them; they name the config surface for the future GPU-side
        # baseline-swap patch (the CPU-side report already runs in _shape when cfg.qae).
        if getattr(cfg, "qae", False):
            config_kwargs.update(qae.qae_grpo_kwargs(cfg))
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
        # Batch-10 GRESO: reduce the run's per-group collapse verdicts (collected in _shape) to
        # ONE epoch-level record — this run's task-epoch was zero-variance iff EVERY group
        # collapsed (greso.epoch_verdict; one informative group is real signal and resets the
        # streak) — then persist ATOMICALLY. Only when the gate is on; failures to persist must
        # never mask a training error.
        if _greso_history is not None:
            if _greso_group_verdicts:
                from forgeloop.training import greso as _greso_mod
                _z = _greso_history.record_epoch(
                    task.task_id, _greso_mod.epoch_verdict(_greso_group_verdicts))
                log(f"  [GRPO] greso: recorded 1 epoch over {len(_greso_group_verdicts)} groups "
                    f"-> z={_z}")
            _greso_persist(cfg, _greso_history, log)
    log(f"  [GRPO] saved adapter to {out_dir}")
    return out_dir
