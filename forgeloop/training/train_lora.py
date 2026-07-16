"""LoRA / QLoRA trainer for ForgeLoop specialist models.

Trains a small base model on the formatted SFT data via PEFT LoRA. On CUDA it uses 4-bit QLoRA
(bitsandbytes) so a ~0.5B model fits a 6 GB GPU; on CPU it falls back to plain LoRA (only viable
for a tiny smoke model). All heavy deps (torch/transformers/peft/trl/datasets/bitsandbytes) are
imported LAZILY inside train(), so the package — and `--dry-run` — work with none of them present.

Modes:
  dry_run() : validate config + data, print the plan, import NOTHING heavy.   (CI-safe)
  train(smoke=True) : tiny-random model, 2 steps, CPU — proves the training loop end to end.
  train()   : real run; defaults to Qwen/Qwen2.5-Coder-0.5B-Instruct (QLoRA on CUDA).

NOTE: trl's trainer API shifts between versions; train() tries the modern SFTConfig API and falls
back to the legacy TrainingArguments path. Run the smoke once on your machine to confirm the exact
kwargs for your installed trl before a long real run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_SMOKE_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    sft_file: str = "dataset/train/sft_chat.jsonl"
    out_dir: str = "models/forgeloop-sft-lora"
    dpo_file: str = "dataset/train/dpo_pairs.jsonl"
    dpo_out_dir: str = "models/forgeloop-dpo-lora"
    beta: float = 0.1  # DPO KL-regularization strength
    grpo_out_dir: str = "models/forgeloop-grpo-lora"
    num_generations: int = 4  # GRPO: completions sampled per prompt
    epochs: float = 1.0
    max_steps: int = -1
    lr: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_qlora: bool = True  # 4-bit on CUDA; ignored on CPU / smoke
    # vLLM-backed generation for GRPO (trl's first-class vLLM integration). OFF by default; needs
    # Linux + `pip install vllm`. Unused on the Windows/CPU smoke path. See train_grpo.train_grpo.
    use_vllm: bool = False
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.3
    seed: int = 0
    dense_reward: bool = False    # Batch-2 P: execution-derived dense partial credit in GRPO reward (OFF by default)
    stage_credit: bool = False    # Batch-9 Upgrade 2: executed step/stage credit (setup stages that ran GREEN) in GRPO reward (OFF by default)
    # --- Batch-9 Upgrade (process reward): execution-derived PROCESS credit from multi-attempt repair
    # trajectories. These fields are read ONLY by the `forgeloop process-data` dry-run /
    # reward_process.build_process_rows — they alter NO existing training path (report-only data path,
    # mirroring the replay_* knobs). cap is a small per-attempt bound STRICTLY below the all-pass anchor
    # (10.0); regression_penalty (>=1.0) makes breaking a passing check at least as costly as making one
    # pass. reward = reality: the process signal is the EXECUTED per-check delta, no model. OFF by default.
    process_cap: float = 1.5                             # max magnitude of a single attempt's process credit; kept strictly below all_pass (10.0)
    process_regression_penalty: float = 1.0              # extra multiplier on the regression (negative) side; floored at 1.0
    # --- Upgrade 1: CIPO correction-RL (OFF by default; opt-in via `train --cipo`). These fields
    # alter NO existing path — they are only read by train_cipo / correction.correction_dry_run.
    correction_file: str = "dataset/repair.jsonl"        # harvested (broken patch + verifier error -> fix) rows
    cipo_out_dir: str = "models/forgeloop-cipo-lora"     # CIPO adapter output dir
    regression_penalty: float = 4.0                      # penalty per check the repair breaks vs the broken patch
    # --- DeepSWE GRPO++ compact filtering (OFF by default; ADDITIVE) ---
    # MASK budget-truncated / timeout trajectories so the policy is neither rewarded nor punished
    # for giving up (uninformative, not incorrect). See forgeloop/training/compact_filter.py.
    compact_filter: bool = False   # master toggle: apply compact filtering to the GRPO reward vector
    mask_timeout: bool = True       # mask trajectories whose executed failure_type == timeout
    mask_truncated: bool = True      # mask completions cut off at the generation budget
    # DeepSWE GRPO++ passthrough knobs -> GRPOConfig (Optional, default None so _supported drops them
    # on old trl -> no behavior change). Set only on the trl>=0.14 GPU box.
    grpo_loss_type: Optional[str] = None                  # GRPOConfig.loss_type (e.g. 'dr_grpo')
    grpo_epsilon_high: Optional[float] = None             # GRPOConfig.epsilon_high (asymmetric clip)
    grpo_scale_rewards: Optional[bool] = None             # GRPOConfig.scale_rewards
    grpo_beta: Optional[float] = None                     # GRPOConfig.beta (KL coef)
    grpo_mask_truncated_completions: Optional[bool] = None  # GRPOConfig.mask_truncated_completions
    # --- Batch-10: GSPO sequence-level importance sampling (arXiv:2507.18071, Qwen) -> GRPOConfig.
    # importance_sampling_level — a SEPARATE GRPOConfig axis from loss_type (requires trl>=0.20;
    # _supported drops it on anything older, including this box's 0.12.2 -> no behavior change).
    # MUST pair with loss_type='grpo': per-token-summing loss types (dr_grpo/cispo/dapo/bnpo)
    # mis-weight sequences under sequence-level IS (trl issue #3823) — train_grpo warns on a bad
    # pairing. GSPO paper hyperparams: grpo_beta 0.0, epsilon 3e-4, epsilon_high 4e-4.
    grpo_importance_sampling_level: Optional[str] = None  # GRPOConfig.importance_sampling_level ('sequence')
    # --- Batch-6 Upgrade 1: correctness-gated EFFICIENCY reward (OFF by default; ADDITIVE). When on,
    # an ALL-PASS patch earns a tiny group-relative speed bonus from measured duration_s, anchored
    # strictly below minimal_diff. See forgeloop/training/reward_efficiency.py + train_grpo.py. ---
    efficiency_reward: bool = False                       # master toggle: add the efficiency bonus to the GRPO reward
    efficiency_cap: float = 1.5                           # max efficiency contribution; forced < minimal_diff by combine_efficiency
    # --- Batch-6 Upgrade 2: DAPO shaping (OFF by default; ADDITIVE). soft_overlong applies a bounded
    # graded length penalty BEFORE truncation; dynamic_sampling is report-only advantage-collapse
    # detection. See forgeloop/training/dapo.py + train_grpo.py. ---
    soft_overlong: bool = False                           # master toggle: subtract the DAPO overlong penalty from the GRPO reward vector
    soft_overlong_cache_len: int = 64                     # width of the overlong-cache window (tokens) the penalty ramps over
    soft_overlong_weight: float = 0.5                     # penalty scale; kept small + strictly below the all_pass/minimal bonus so it never flips a correct patch below an incorrect one
    dynamic_sampling: bool = False                        # report-only: measure the fraction of advantage-collapsed GRPO groups (resampling is a GPU-box trainer concern)
    # --- Batch-9 Upgrade 3: DAPO dynamic sampling / advantage-collapse RESAMPLING (OFF by default;
    # ADDITIVE). Batch-6 shipped detection (dynamic_sampling, report-only). This adds the POLICY: when
    # dynamic_resample, train_grpo computes a BOUNDED resample plan over the observed group reward
    # vectors and LOGS it (report-only on CPU; the trl>=0.14 GPU-box trainer consumes the dynamic-
    # sampling kwargs below and executes the re-draw). No model scores/gates anything; the reward vector
    # is untouched. See forgeloop/training/resample.py + train_grpo.py. ---
    dynamic_resample: bool = False                        # master toggle: log the DAPO resample plan over advantage-collapsed GRPO groups (report-only; re-draw runs on the GPU box)
    max_resample_frac: float = 0.5                        # only used when dynamic_resample: cap the resample set at floor(max_resample_frac * n_groups) so a bounded fraction is re-drawn, never the whole batch
    # DAPO dynamic-sampling GRPOConfig passthrough knobs (Optional, default None so _supported drops
    # them on old trl -> no behavior change). Set only on the trl>=0.14 GPU box; the CPU-pinned
    # trl 0.12.2 has no GRPOConfig, so all are dropped. See resample.dapo_dynamic_sampling_kwargs.
    dynamic_num_generations: Optional[int] = None         # GRPOConfig.num_generations (wider group G for dynamic sampling; leaves cfg.num_generations, which sizes the batch, untouched)
    dynamic_generation_batch_size: Optional[int] = None   # GRPOConfig.generation_batch_size (oversample prompts per round so collapsed groups can be replaced)
    dynamic_num_iterations: Optional[int] = None          # GRPOConfig.num_iterations (per-batch resample/optimization iterations mu)
    # --- Batch-9 Upgrade 4: difficulty-normalized GRPO advantage (OFF by default; ADDITIVE). When on,
    # each GRPO group's mean-centered reward spread is scaled by a bounded DIFFICULTY factor from the
    # group's MEASURED empirical all-pass rate (harder group -> larger factor), so a rare hard-task
    # success carries appropriate gradient weight. Order-PRESERVING within a group (never reorders a
    # correct patch below an incorrect one); byte-identical when off. See forgeloop/training/advantage.py
    # + train_grpo.py::_shape. reward = reality (the pass-rate is real RewardResult.passed verdicts). ---
    difficulty_advantage: bool = False                    # master toggle: difficulty-normalize the FINAL GRPO reward vector's within-group spread
    difficulty_alpha: float = 1.0                         # difficulty sharpness; larger == more up-weight for hard (low-pass-rate) groups
    # Native difficulty/scale knob passthrough -> GRPOConfig (Optional, default None so _supported drops
    # it on old trl -> no behavior change). trl's scale_rewards toggles GRPO's std-scaling of advantages,
    # the closest native lever to this group-relative rescale; set only on the trl>=0.14 GPU box.
    difficulty_scale_rewards: Optional[bool] = None       # GRPOConfig.scale_rewards (native advantage-scaling toggle)
    # DAPO GRPOConfig passthrough knobs (Optional, default None so _supported drops them on old trl ->
    # no behavior change). DAPO's asymmetric clip-higher; set only on the trl>=0.14 GPU box.
    dapo_epsilon_low: Optional[float] = None              # GRPOConfig.epsilon (PPO low clip)
    dapo_epsilon_high: Optional[float] = None             # GRPOConfig.epsilon_high (DAPO clip-higher)
    # --- Batch-10: GRESO pre-rollout task skipping (arXiv:2506.02177, NeurIPS'25; OFF by default;
    # ADDITIVE). When `greso`, train_grpo consults forgeloop/training/greso.py BEFORE rollout: a task
    # whose GRPO group was zero-variance (dapo.is_degenerate_group — the ONE collapse definition) for
    # z consecutive epochs is skipped with p_skip = 1 - greso_pe**z; the exploration floor (greso_pe
    # STRICTLY > 0) means no task is ever permanently abandoned. Post-rollout, each group's REAL
    # reward vector is recorded back into the rolling history (optionally persisted). reward =
    # reality: selection only reallocates rollout compute — it never scores or reshapes any reward.
    # Distinct from curriculum.py (static offline) and resample.py (post-rollout re-draw). ---
    greso: bool = False                                   # master toggle: GRESO pre-rollout zero-variance skip
    greso_pe: float = 0.9                                 # per-epoch keep base (exploration floor); MUST be in (0,1]; 1.0 = never skip
    greso_state_path: Optional[str] = None                # optional json file persisting the per-task z streaks across runs
    # --- Batch-10: IcePop train/infer-mismatch knobs (GLM-5 arXiv:2602.15763 Sec 3.2; origin Ring-1T
    # arXiv:2510.18855; OFF by default). pop(rho, lo, hi) is a two-sided HARD MASK — an out-of-band
    # train/infer probability-ratio token contributes ZERO gradient — NOT a PPO clip (which merely
    # saturates). The knobs are INERT passthroughs today: no released GRPOConfig defines icepop_*
    # kwargs, so _supported always drops them; they name the config surface for the future GPU-side
    # GRPOTrainer loss patch and gate the CPU-side monitor (icepop.icepop_report), whose
    # masked_fraction climbing means the vLLM rollout distribution is drifting from the trainer. ---
    icepop: bool = False                                  # master toggle: forward icepop_* knobs (inert today) + the report hook
    icepop_beta: Optional[float] = 2.0                    # symmetric ratio band [1/beta, beta] (GLM-5 uses beta=2); only read when icepop
    icepop_lo: Optional[float] = None                     # explicit lower ratio bound (Ring-1T used 0.5); set BOTH lo and hi or neither
    icepop_hi: Optional[float] = None                     # explicit upper ratio bound (Ring-1T used 5.0)
    # --- Batch-11: VeRPO density CALIBRATION of the dense term's per-check weights (arXiv:2601.03525;
    # inert unless dense_reward). "difficulty" = the Batch-2 exp(-alpha*rho) weighting, byte-identical;
    # "verpo" divides each weight by a Gaussian-KDE estimate of its pass-rate neighborhood's crowding
    # (w' = exp(-alpha*rho)/(N_hat(rho)+delta)) so a lone frontier check is not out-massed by a crowd of
    # easy checks (VeRPO's cardinality bias — the flaw that makes NAIVE pass-rate shaping fail per
    # arXiv:2605.02944). Same anchored dense path (dense_cap << all_pass); see training/verpo.py. ---
    dense_calibration: str = "difficulty"                 # dense per-check weighting: "difficulty" (Batch-2) | "verpo" (density-calibrated)
    verpo_bandwidth: float = 0.1                          # Gaussian-KDE bandwidth over pass-rates; only read when dense_calibration="verpo"
    verpo_delta: float = 0.25                             # KDE damping floor (bounds the sparse-region boost); only read when dense_calibration="verpo"
    # --- Batch-11: QAE quantile-baseline advantage (arXiv:2509.22611, ICLR'26; OFF by default).
    # Swaps GRPO's group-MEAN advantage baseline for the group K-QUANTILE: on hard prompts only rare
    # successes get positive advantage, on easy prompts only remaining failures get negative — the
    # entropy-stabilizing two-regime gate. A baseline swap CANNOT be emulated by reward shaping (trl
    # re-centers on the mean downstream), so on this box cfg.qae gates a REPORT-ONLY per-group monitor
    # (qae.qae_report: how many members QAE would zero / sign-flip vs the mean baseline) and the inert
    # qae_* GRPOConfig passthrough for the future GPU-side trainer patch. Math-only published evidence
    # — treat as an A/B hypothesis on code, not a proven upgrade. See training/qae.py. ---
    qae: bool = False                                     # master toggle: log the QAE re-baselining report per group + forward qae_* knobs (inert today)
    qae_k: Optional[float] = 0.75                         # quantile level K in (0,1]; only read when qae
    # --- Batch-11: group-level gradient-CANCELLATION audit (arXiv:2605.02944; OFF by default;
    # report-only). Counts, per GRPO group, pairs of completions with CONFLICTING partial solutions
    # (A passes check x / fails y, B the reverse) and flags the pairs whose rewards TIE — equal
    # mean-centered advantage pulling in conflicting directions is the paper's cancellation signature.
    # Never mutates the reward vector; a persistently high cancel_suspect_fraction is the cue to prefer
    # the binary anchor / calibrated dense mode over flat partial credit. See training/cancel_audit.py. ---
    shaping_audit: bool = False                           # master toggle: log the per-group cancellation report (report-only)
    # --- Batch-11: CodeRL+ semantic-alignment data factory (arXiv:2510.18471, ACL'26; additive data
    # path only — alters NO training path, mirroring the replay_*/process_* knobs). Repurposes FAILED
    # rollouts (test-failing but still-running standalone programs) into execution-VERIFIED chat rows:
    # predict the program's final variable values, answer key = what the interpreter actually produced
    # (training/semalign.py; `forgeloop semalign-data`). Biggest published gains at small-model scale.
    # SECURITY: building rows EXECUTES the candidate programs locally (python -I, temp cwd, timeout —
    # LocalSandbox trust level); point it only at your own pipeline's rollouts. ---
    semalign_file: str = "dataset/semalign_src.jsonl"     # failed-rollout records {task_id, code, passed} the factory reads
    semalign_out: str = "dataset/train/semalign_chat.jsonl"  # where `forgeloop semalign-data --write` puts the chat rows
    semalign_timeout_s: float = 10.0                      # hard per-program execution timeout (seconds)
    semalign_max_rows: int = 500                          # cap on emitted rows (the report counts what the cap dropped)
    # --- Batch-6 Upgrade 3: RLEP prioritized experience replay (OFF by default). Read only by the
    # `forgeloop replay` dry-run / replay.build_replay_buffer; alters NO existing training path. ---
    replay_file: str = "dataset/"                         # harvested dir (or a file inside it) the replay buffer reads
    replay_alpha: float = 1.0                             # PER sharpening exponent (0 == uniform; larger == sharper prioritization)
    replay_dedup: bool = False                            # collapse near-duplicate experiences (via sig_dedup) before prioritizing

    @classmethod
    def from_yaml(cls, path) -> "TrainConfig":
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data = data.get("training", data)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def _validate_data(sft_file) -> int:
    p = Path(sft_file)
    if not p.exists():
        raise FileNotFoundError(
            f"SFT file not found: {p}. Format your harvested data first: "
            "python -c \"from forgeloop.training.format import build_sft; build_sft()\""
        )
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "messages" not in obj:
            raise ValueError(f"{p}: each SFT row must contain a 'messages' list")
        n += 1
    if n == 0:
        raise ValueError(f"SFT file {p} has no rows")
    return n


def dry_run(cfg: TrainConfig) -> dict:
    """Validate config + data and return the training plan. Imports nothing heavy."""
    n = _validate_data(cfg.sft_file)
    return {
        "mode": "dry-run",
        "base_model": cfg.base_model,
        "sft_file": str(cfg.sft_file),
        "sft_rows": n,
        "lora": {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout},
        "qlora_4bit_on_cuda": cfg.use_qlora,
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "out_dir": cfg.out_dir,
    }


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _bind_dtensor() -> None:
    """Best-effort: ensure `torch.distributed.tensor` is bound as an attribute of
    `torch.distributed` before peft touches it.

    peft >=0.17 gates on `_torch_supports_dtensor = torch.__version__ >= 2.5.0` (version only) and
    then, inside get_peft_model, accesses `torch.distributed.tensor.DTensor` as an *attribute*. On
    torch 2.5.x a bare `import torch` does NOT auto-bind the `torch.distributed.tensor` submodule,
    so that attribute access raises `AttributeError: module 'torch.distributed' has no attribute
    'tensor'`. Importing the submodule once binds it onto the parent and the check succeeds. Wrapped
    so it is a no-op on builds without the submodule (peft's version gate handles those). Mirrors the
    FSDPModule shim in train_dpo — additive version-drift compatibility, no behavior change."""
    try:  # pragma: no cover - environment-dependent
        import torch.distributed.tensor  # noqa: F401  (import for its binding side effect)
    except Exception:  # noqa: BLE001
        pass


def _render(messages, tok) -> str:
    """Render a chat into a single training string. Use the model's chat template when it has
    one (real models like Qwen); otherwise a simple role-tagged concat (tiny smoke models)."""
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False)
    eos = tok.eos_token or ""
    return "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in messages) + eos


def train(cfg: TrainConfig, smoke: bool = False, log=print) -> str:
    """Run training. Returns the output dir. Raises a clear error if deps are missing."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "training needs: pip install torch transformers peft trl datasets "
            "(+ bitsandbytes for 4-bit QLoRA on CUDA). Missing: " + str(exc)
        ) from exc

    _validate_data(cfg.sft_file)
    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    use_qlora = cfg.use_qlora and cuda and not smoke
    if use_qlora:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            log("  bitsandbytes not installed -> plain fp16 LoRA (fine for a <=1B model on a 6GB GPU)")
            use_qlora = False
    log(f"  base_model={base_model}  cuda={cuda}  qlora_4bit={use_qlora}")

    quant = None
    model_dtype = None
    if use_qlora:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
    elif cuda:
        model_dtype = torch.float16  # fp16 weights on GPU keep a 0.5B model well within 6GB

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant, torch_dtype=model_dtype,
        device_map="auto" if cuda else None,
    )
    _bind_dtensor()  # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute (torch 2.5)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=None if smoke else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    ds = load_dataset("json", data_files=str(cfg.sft_file), split="train")
    if smoke:
        ds = ds.select(range(min(4, len(ds))))
    ds = ds.map(lambda ex: {"text": _render(ex["messages"], tok)},
                remove_columns=[c for c in ds.column_names if c != "text"])

    out_dir = cfg.out_dir + ("-smoke" if smoke else "")
    _run_sft_trainer(model, tok, ds, cfg, out_dir, smoke, log)
    log(f"  saved adapter to {out_dir}")
    return out_dir


def _supported(fn, kwargs: dict) -> dict:
    """Filter kwargs to those `fn` actually accepts (so we survive trl/transformers API drift:
    e.g. max_seq_length->max_length on SFTConfig, tokenizer->processing_class on SFTTrainer)."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _run_sft_trainer(model, tok, ds, cfg: TrainConfig, out_dir: str, smoke: bool, log) -> None:
    """Construct + run trl's SFTTrainer, passing only the kwargs each class accepts so the same
    code works across trl/transformers versions."""
    from trl import SFTConfig, SFTTrainer

    config_kwargs = dict(
        output_dir=out_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        max_steps=2 if smoke else cfg.max_steps,
        logging_steps=1,
        save_strategy="no" if smoke else "epoch",
        report_to=[],
        seed=cfg.seed,
        # CPU vs GPU precision: transformers won't infer CPU training — be explicit.
        use_cpu=not _cuda_available(),
        no_cuda=not _cuda_available(),  # older transformers name
        bf16=False,
        fp16=_cuda_available() and not smoke,
        dataset_text_field="text",
        # the sequence-length kwarg was renamed across trl versions; offer both names and let
        # _supported keep whichever this trl actually defines.
        max_length=cfg.max_seq_len,
        max_seq_length=cfg.max_seq_len,
    )
    args = SFTConfig(**_supported(SFTConfig.__init__, config_kwargs))

    trainer = SFTTrainer(**_supported(SFTTrainer.__init__, dict(
        model=model, args=args, train_dataset=ds,
        processing_class=tok, tokenizer=tok,  # one of these survives per version
    )))
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)


# --- DPO (preference) training on chosen/rejected pairs ------------------------------------


def _validate_dpo_data(dpo_file) -> int:
    p = Path(dpo_file)
    if not p.exists():
        raise FileNotFoundError(
            f"DPO file not found: {p}. Format your harvested data first: "
            "python -c \"from forgeloop.training.format import build_dpo; build_dpo()\""
        )
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        for key in ("prompt", "chosen", "rejected"):
            if key not in obj:
                raise ValueError(f"{p}: each DPO row must contain '{key}'")
        n += 1
    if n == 0:
        raise ValueError(f"DPO file {p} has no rows")
    return n


def dpo_dry_run(cfg: TrainConfig) -> dict:
    """Validate the preference data + config and return the plan. Imports nothing heavy."""
    n = _validate_dpo_data(cfg.dpo_file)
    return {
        "mode": "dpo-dry-run",
        "base_model": cfg.base_model,
        "dpo_file": str(cfg.dpo_file),
        "dpo_pairs": n,
        "beta": cfg.beta,
        "lora": {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout},
        "qlora_4bit_on_cuda": cfg.use_qlora,
        "out_dir": cfg.dpo_out_dir,
    }


def train_dpo(cfg: TrainConfig, smoke: bool = False, log=print) -> str:
    """DPO-train a LoRA on (prompt, chosen, rejected) pairs. Returns the output dir."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # trl >=1.x imports torch.distributed.fsdp.FSDPModule (added in torch 2.6). On older
        # torch the import fails even for single-device DPO, which never uses FSDP. Shim the
        # missing symbol so the import succeeds; the dummy is never instantiated without FSDP.
        import torch.distributed.fsdp as _fsdp

        if not hasattr(_fsdp, "FSDPModule"):
            class _FSDPModuleShim:  # noqa: N801 - stand-in for a symbol we don't use
                pass

            _fsdp.FSDPModule = _FSDPModuleShim
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "DPO training needs: pip install torch transformers peft trl datasets "
            "(+ bitsandbytes for 4-bit QLoRA on CUDA). Missing: " + str(exc)
        ) from exc

    _validate_dpo_data(cfg.dpo_file)
    base_model = _SMOKE_MODEL if smoke else cfg.base_model
    cuda = _cuda_available()
    use_qlora = cfg.use_qlora and cuda and not smoke
    if use_qlora:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            log("  bitsandbytes not installed -> plain fp16 LoRA")
            use_qlora = False
    log(f"  [DPO] base_model={base_model} cuda={cuda} qlora_4bit={use_qlora} beta={cfg.beta}")

    quant = None
    model_dtype = None
    if use_qlora:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
    elif cuda:
        model_dtype = torch.float16

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant, torch_dtype=model_dtype,
        device_map="auto" if cuda else None,
    )
    _bind_dtensor()  # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute (torch 2.5)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=None if smoke else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    ds = load_dataset("json", data_files=str(cfg.dpo_file), split="train")
    if smoke:
        ds = ds.select(range(min(4, len(ds))))

    out_dir = cfg.dpo_out_dir + ("-smoke" if smoke else "")
    config_kwargs = dict(
        output_dir=out_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        max_steps=2 if smoke else cfg.max_steps,
        logging_steps=1,
        save_strategy="no" if smoke else "epoch",
        report_to=[],
        seed=cfg.seed,
        use_cpu=not cuda,
        no_cuda=not cuda,
        bf16=False,
        fp16=cuda and not smoke,
        beta=cfg.beta,
        max_length=cfg.max_seq_len,
        max_prompt_length=cfg.max_seq_len // 2,
    )
    args = DPOConfig(**_supported(DPOConfig.__init__, config_kwargs))
    # ref_model=None: with a PEFT model, trl uses the base (adapters disabled) as the reference.
    trainer = DPOTrainer(**_supported(DPOTrainer.__init__, dict(
        model=model, ref_model=None, args=args, train_dataset=ds,
        processing_class=tok, tokenizer=tok,
    )))
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    log(f"  [DPO] saved adapter to {out_dir}")
    return out_dir
