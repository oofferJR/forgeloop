# ForgeLoop GPU runbook — run the real verifier-grounded RL end-to-end

Everything ForgeLoop harvests offline (Batches 1–12) exists to feed **one payoff: RL where the reward
is the real toolchain**. That RL is GPU-gated — the CPU dev box pins `torch 2.5.1+cpu` and `trl 0.12.2`
(no `GRPOTrainer`). This is the single, ordered walk-through to run it for real on a 24 GB box, wiring
in the execution-derived reward shaping from Batches 3/6/9.

> **reward = reality holds throughout.** Every knob below is computed from what ACTUALLY EXECUTED
> (per-check pass/fail, measured `duration_s`, real pass verdicts, mutation kills) and is ANCHORED
> strictly below end-to-end correctness — none can outrank actually passing the checks. No model
> scores, gates, or decides anything.

This runbook is the **orchestration layer** over three deeper docs — read them for the details it
points at, don't duplicate:
- [`docs/TRAIN_DEFERRED.md`](./TRAIN_DEFERRED.md) — per-capability reference (verifier ORM, DPO/GRPO,
  vLLM), the `_bind_dtensor`/`FSDPModule` shims, and the exact version table.
- [`docs/TRAIN_ON_GPU.md`](./TRAIN_ON_GPU.md) — the single-GPU QLoRA SFT walk-through + OOM tuning.

> **Windows GPU box:** drive every training command through the torch-first shim
> `python scripts/forgeloop_ml.py <subcommand> ...` (loads torch's DLLs before pydantic/numpy).
> **Linux:** `python -m forgeloop.cli <subcommand> ...` is identical. `--dry-run` never needs torch.

---

## 0. One-time environment (Linux + CUDA, or Windows + CUDA)

```bash
# torch >= 2.6 so peft's torch.distributed.tensor.DTensor exists AND trl's native vLLM path works.
pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.46" "peft>=0.13" "datasets>=2.21" accelerate
pip install bitsandbytes                 # 4-bit QLoRA (CUDA)
pip install "trl>=0.14"                  # GRPOTrainer/GRPOConfig live in trl >= 0.14 (NOT 0.12.x)
pip install vllm                         # only for use_vllm: true — match the version to your trl
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.__version__)"
```

Then confirm ForgeLoop sees it — this needs no torch and tells you exactly what's missing:

```bash
forgeloop doctor        # python / git / torch / trl / datasets / bitsandbytes / vllm checklist
```

---

## 1. Prepare the data (offline — no GPU)

Every stream below is derived from **real verified runs** already in `runs/` and `dataset/`.

```bash
forgeloop format-data --dedup                 # runs/ -> dataset/train/{sft_chat,dpo_pairs}.jsonl
forgeloop format-data --minhash-dedup         # (Batch 6) also collapse NEAR-duplicate trajectories
forgeloop process-data                        # (Batch 9) per-attempt PROCESS credit from real per-check deltas
forgeloop replay --alpha 1.0                  # (Batch 6, RLEP) prioritized warm-start buffer (verified value first)
```

**Audit the judge before you train against it** (Batches 1/4/7/8 — this is the whole thesis):

```bash
forgeloop verify-verifier --task <task>.yaml  # cheat gauntlet + mutation kill-rate + flaky screen
forgeloop assess         --task <task>.yaml   # graded oracle-strength score + admission verdict
```

A task whose oracle is weak/gameable/impossible should NOT enter RL — `assess` tells you, and
`generate --gate-oracle` (or `loop --gate-oracle`) quarantines them at generation time.

---

## 2. The reward recipe — what each knob does, and that it's anchored

`configs/training.24gb.full.yaml` turns on the **recommended** subset. Every value is grounded in
execution and bounded below correctness. Full menu:

| Knob (`training:`) | Batch | What it rewards/shapes (all from EXECUTION) | Anchor |
|---|---|---|---|
| `dense_reward` | 2/3 | per-check partial credit, group-pass-rate weighted | capped < all-pass (10.0) |
| `stage_credit` | 9 | setup/build stages that ran GREEN | < one per-check bonus |
| `efficiency_reward` (+`efficiency_cap`) | 6 | rank-based speed from measured `duration_s`, ALL-PASS only | `efficiency_cap` < minimal-diff (2.0) |
| `compact_filter` (+`mask_timeout`/`mask_truncated`) | 3 | MASKS budget-truncated/timeout give-ups (~0 gradient) | never rewards giving up |
| `soft_overlong` (+`_cache_len`/`_weight`) | 6 | graded length penalty near the budget (DAPO) | bounded < correctness |
| `dynamic_sampling` / `dynamic_resample` (+`max_resample_frac`) | 6/9 | detect + re-draw zero-advantage groups | report/redraw only |
| `difficulty_advantage` (+`difficulty_alpha`) | 9 | scale group spread by measured all-pass rate | rank-PRESERVING (never reorders correct) |
| `grpo_*` / `dapo_epsilon_*` | 3/6 | DeepSWE/DAPO GRPOConfig passthrough | dropped by `_supported` on old trl |

Confirm what's active WITHOUT touching a GPU — the dry-run reports every knob:

```bash
forgeloop train --grpo --dry-run --rl-task <task>.yaml --config configs/training.24gb.full.yaml
#   -> compact_filter: true, efficiency_reward: true, dense/stage on, deepswe/dapo passthrough dicts, ...
```

---

## 3. Run the RL (GRPO / CIPO)

```bash
# GRPO: sample num_generations completions per prompt, score EACH by re-running the real verifier,
# relative-advantage update. The reward IS the real toolchain (training/reward.py) + the shaping above.
forgeloop train --grpo --rl-task <task>.yaml --config configs/training.24gb.full.yaml
#   -> models/forgeloop-grpo-lora-7b

# CIPO (Batch 3): fold the REPAIR loop into RL — sample a fix for a real broken patch (dataset/
# repair.jsonl), reward = re-run the verifier MINUS a regression penalty for any check the fix breaks.
forgeloop train --cipo --rl-task <task>.yaml --config configs/training.24gb.full.yaml
#   -> models/forgeloop-cipo-lora-7b
```

The `--rl-task`'s `verifier.checks` define the reward; it must have at least one check. Without
`use_vllm`, GRPO samples through plain `transformers.generate` (correct, just slower) — see
[`TRAIN_DEFERRED.md` §4](./TRAIN_DEFERRED.md) for the vLLM-colocate recipe.

---

## 4. Gate before you promote (don't ship a worse adapter)

A trained adapter is a *claim*. Judge it on held-out tasks by how many actually go GREEN — never by a
vibe (same `run_task`/verifier path as everything else):

```bash
forgeloop eval --tasks <held_out>.yaml --models configs/models.yaml \
  --challenger configs/models.challenger.yaml --min-gain 0.0
# exit 0 (promote=true) only if the challenger beats the incumbent by >= min-gain.
forgeloop bench --tasks <held_out>.yaml --k 5 --best-of-n 4   # pass@1 / pass@k scoreboard
```

If you trained the verifier ORM (`train-verifier`), best-of-N can rank candidates without executing;
a bad ORM is caught by its held-out calibration gate and by reality re-executing the winner.

---

## 5. One command, end-to-end

`scripts/gpu_rl_pipeline.py` runs §1 → §3 → §4 in order. It is **dry-run by default** (prints the plan
+ validates every step with no torch); pass `--execute` on the GPU box to actually run it.

```bash
python scripts/gpu_rl_pipeline.py --rl-task <task>.yaml --config configs/training.24gb.full.yaml
python scripts/gpu_rl_pipeline.py --rl-task <task>.yaml --config configs/training.24gb.full.yaml --execute
#   Windows GPU box: python scripts/gpu_rl_pipeline.py ... --python "python scripts/forgeloop_ml.py"
```

---

## What is NOT yet run for real

Batches 3/6/9 built and offline-verified all of the above, but the actual GPU RL has **never been
executed** — this runbook is the turnkey path to do so. When you run it, capture the reward curve and
an `eval`/`bench` before-vs-after; that's the first real evidence the shaping earns its keep. Two items
still need a real Docker box (not this runbook): the egress-allowlist proxy sidecar for
`VerifierSpec.network_name`, and per-container deterministic-env via `docker exec` (Batch 12 notes).
