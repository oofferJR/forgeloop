# Deferred training runbook (needs a GPU / Linux box)

> **Looking for the one, ordered end-to-end recipe** (data prep → audit the judge → GRPO/CIPO with
> the Batch 3/6/9 anchored reward shaping → gate)? See **[docs/GPU_RUNBOOK.md](./GPU_RUNBOOK.md)** +
> `configs/training.24gb.full.yaml` + `scripts/gpu_rl_pipeline.py`. This file is the per-capability
> reference it points at.

This is the turnkey runbook for the ForgeLoop training paths that **cannot** run on the CPU dev
box (no CUDA; `torch 2.5.1+cpu`). Everything here is **opt-in and OFF by default** — nothing in this
doc changes default behavior. For the single-GPU QLoRA SFT walk-through on a Windows RTX 2060, see
**[docs/TRAIN_ON_GPU.md](./TRAIN_ON_GPU.md)** (not duplicated here); this doc covers the *verifier
ORM*, *DPO/GRPO*, and the *vLLM-for-GRPO* recipe, plus the exact version constraints.

> Run everything from the repo root: `C:\Users\jaabi\Downloads\forgeloop` (or your Linux checkout).
> On **Windows**, drive training through the torch-first shim so torch's native DLLs load before
> pydantic/numpy (`scripts/forgeloop_ml.py`). On **Linux** the plain CLI is fine:
>
> | Platform | Invoke training as |
> |----------|--------------------|
> | Windows  | `python scripts/forgeloop_ml.py <subcommand> ...` |
> | Linux    | `python -m forgeloop.cli <subcommand> ...` |
>
> `scripts/forgeloop_ml.py` just `import torch` first, then calls `forgeloop.cli:main`, so every
> flag below is identical between the two columns. `--dry-run` never needs torch and runs anywhere.

---

## What is proven locally vs what needs the GPU box

| Capability | Proven on this CPU box? | Where it really runs |
|---|---|---|
| `train --dry-run` (SFT plan + row count) | **Yes** — 315 SFT rows | n/a (no torch) |
| `train --dpo --dry-run` (preference plan) | **Yes** — 143 pairs | n/a (no torch) |
| `train --grpo --dry-run` (RL plan, `"vllm": false`) | **Yes** | n/a (no torch) |
| `train --grpo --dry-run` with `use_vllm: true` → `"vllm": true` | **Yes** | n/a (no torch) |
| `train-verifier --dry-run` (harvest + label) | **Yes** — ~245–257 rows (grows as you run tasks) | n/a (no torch) |
| Real verifier ORM training (`train-verifier --smoke`) | **Yes (CPU smoke)** — via the `_bind_dtensor` shim | full-scale: GPU box |
| Real SFT / DPO LoRA (`train --smoke`, `train --dpo --smoke`) | **Yes (CPU smoke)** — `trl 0.12.2` + the shim | full-scale: GPU box |
| Real GRPO RL (`train --grpo`) | **No** — the CPU pin `trl 0.12.2` lacks `GRPOTrainer` (needs `trl>=0.14`) | Linux + GPU box |
| vLLM-backed GRPO sampling (`use_vllm: true`) | **No** — vLLM is Linux+CUDA only | Linux + GPU box |
| `run --best-of-n N --verifier <dir>` (ORM ranking) | **Yes (CPU smoke)** — loads + ranks the ORM via the shim | full-scale: GPU box |
| `run --best-of-n N` (execution-grounded, no ORM) | Yes (runs the real verifier N×, no model) | CPU or GPU |

**The `_bind_dtensor` shim (why CPU smokes actually work).** `peft 0.19.1` unconditionally
dereferences `torch.distributed.tensor.DTensor` inside `get_peft_model`, but a bare `import torch`
does **not** bind that submodule on `torch 2.5.x`, so a real `get_peft_model(...)` would otherwise
raise:

```
AttributeError: module 'torch.distributed' has no attribute 'tensor'
```

ForgeLoop ships a one-line additive helper `_bind_dtensor()` (in `forgeloop/training/train_lora.py`,
mirroring the existing `FSDPModule` shim) that binds the submodule before every `get_peft_model` /
`PeftModel.from_pretrained` call site — SFT, DPO, GRPO, the verifier trainer, `VerifierScorer`, and
`hf_local`. With it, **5 of 6 CPU smokes pass on `torch 2.5.1+cpu`**: `train-verifier --smoke`,
`VerifierScorer` load+score, `run --best-of-n --verifier`, `train --smoke`, and `train --dpo --smoke`.
Only GRPO is blocked, because the CPU-pinned `trl 0.12.2` predates `GRPOTrainer` (added in trl 0.14).
For **full-scale** training still use a **torch ≥ 2.6** CUDA wheel on the GPU box, where
`torch.distributed.tensor` exists natively (the shim is then a harmless no-op).

---

## 0. One-time GPU-box environment

The CPU box has `torch 2.5.1+cpu` and intentionally **lacks** `vllm` and `bitsandbytes` (both are
Linux/CUDA-only — never install them on Windows/CPU). On the GPU box, install a CUDA torch first,
then the ML stack:

```bash
# Linux + CUDA box. Use torch >= 2.6 so peft 0.19.x's torch.distributed.tensor.DTensor exists
# AND so trl's native vLLM weight-sync path is available (it wants torch >= 2.6).
pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.46" "peft>=0.13" "datasets>=2.21" accelerate
pip install bitsandbytes                 # 4-bit QLoRA (CUDA only)
pip install "trl>=0.14"                  # GRPOTrainer lives in trl >= 0.14 (NOT in 0.12.x)
pip install vllm                         # only if you want vLLM-backed GRPO (section 4)
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.__version__)"
```

### 24 GB VRAM profile (RTX 3090 / 4090 / A5000 / A10)

24 GB comfortably runs a **7B base in 4-bit QLoRA** — a big step up from the 6 GB-tuned 0.5B default.
A ready profile lives at **`configs/training.24gb.yaml`** (`Qwen2.5-Coder-7B-Instruct`, QLoRA, batch 2
× grad-accum 8 @ seq 2048, `num_generations: 8`, `use_vllm: true` colocate at 0.45 GPU-mem). Use it
in place of `configs/training.yaml` for every training subcommand:

```bash
forgeloop train --config configs/training.24gb.yaml                         # SFT (7B QLoRA)
forgeloop train --dpo --config configs/training.24gb.yaml                    # DPO
forgeloop train-verifier --config configs/training.24gb.yaml                 # verifier ORM (7B)
forgeloop train --grpo --rl-task <task>.yaml --config configs/training.24gb.yaml   # GRPO (+vLLM)
```

Sizing notes: 7B in 4-bit is ~5 GB of weights, leaving ample room for LoRA optimizer state +
activations at seq 2048. **14B** QLoRA also fits 24 GB but is tight — drop `batch_size` to 1 and
`max_seq_len` to 1024. For fast iteration, set `base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct` and
`use_qlora: false` (fp16 LoRA). With `use_vllm: true`, keep `vllm_gpu_memory_utilization` ≤ 0.45 so
the trainer keeps enough VRAM alongside the colocated vLLM sampler.

> **Why `trl>=0.14`:** the locally-pinned `trl 0.12.2` (chosen on the CPU box to keep
> `transformers 4.46.2` and dodge a pyarrow DLL lock) **has no `GRPOConfig`/`GRPOTrainer` at all** —
> a real `train --grpo` would raise `RuntimeError("GRPO needs: pip install ... trl ...")`. SFT and
> DPO *do* work on 0.12.2. Bump to `trl>=0.14` on the GPU box for GRPO; see section 5 for the
> vLLM-aware version guidance.

---

## 1. Real verifier ORM training (then best-of-N ranking)

The ORM (Outcome Reward Model) learns to predict `P(the real verifier passes)` for a candidate
patch, so best-of-N ranks candidates cheaply and runs the real tests only on the winner. **The
training data is already harvested for free** — every attempt under `runs/` is labeled by its real
pass/fail verdict. The local dry-run already reports **~250 labeled rows** from the existing `runs/`
(it was 245 at 157 pos / 88 neg, and grows by a few rows each time you `run` a task); you do **not**
need to harvest more to start.

```bash
# 0) (optional) harvest more trajectories first — each `run` appends labeled attempts to runs/
python -m forgeloop.cli run examples/tasks/python_empty_input.yaml      # offline scripted demo
#    ...or solve real tasks with a wired model; every attempt is auto-labeled by the real verifier.

# 1) inspect the harvested ORM dataset without touching torch (works anywhere)
python -m forgeloop.cli train-verifier --config configs/training.yaml --dry-run

# 2) REAL ORM training on the GPU box (4-bit base on CUDA; reads the `verifier:` section)
#    Windows GPU box: python scripts/forgeloop_ml.py train-verifier --config configs/training.yaml
python -m forgeloop.cli train-verifier --config configs/training.yaml
#    -> writes the LoRA adapter + verifier_meta.json to  models/forgeloop-verifier
```

Then use the ORM to rank best-of-N coder candidates (the SWE-Gym ORM trick):

```bash
# Windows GPU box: python scripts/forgeloop_ml.py run <task> --best-of-n 8 --verifier models/forgeloop-verifier
python -m forgeloop.cli run <task>.yaml --best-of-n 8 --verifier models/forgeloop-verifier
```

- With `--verifier <dir>` the ORM ranks candidates **without executing them**; the real verifier
  then runs only on the winner, so a wrong ORM guess is always caught by reality.
- Without `--verifier`, `--best-of-n N` is execution-grounded: it applies each candidate and runs
  the real verifier N times (works on CPU, no model needed — the one "No"-table row that's portable).

---

## 2. Real SFT and DPO LoRA

Both reuse `configs/training.yaml` (`training:` section) and land a LoRA adapter under `models/`.
`trl 0.12.2` is sufficient for these (no GRPO needed).

```bash
# Format harvested trajectories into SFT + DPO files (writes dataset/train/*.jsonl)
python -m forgeloop.cli format-data

# Plan-only (no torch; runs anywhere)
python -m forgeloop.cli train --config configs/training.yaml --dry-run          # 315 SFT rows
python -m forgeloop.cli train --dpo --dry-run                                    # 143 DPO pairs

# REAL runs on the GPU box (Windows: prefix `python scripts/forgeloop_ml.py` instead of `-m forgeloop.cli`)
python -m forgeloop.cli train --config configs/training.yaml          # SFT  -> models/forgeloop-sft-lora
python -m forgeloop.cli train --dpo --config configs/training.yaml    # DPO  -> models/forgeloop-dpo-lora
```

4-bit QLoRA kicks in automatically when CUDA + `bitsandbytes` are present (`use_qlora: true`); on a
CPU box it is ignored. For OOM tuning on a 6 GB card, see
[docs/TRAIN_ON_GPU.md](./TRAIN_ON_GPU.md#if-you-hit-cuda-oom-on-6-gb).

---

## 3. Real GRPO RL (reward = reality)

GRPO optimizes the policy directly against the **verifier-grounded reward**: for each prompt the
model samples G completions, each is applied and scored by running the *real* verifier
(`forgeloop/training/reward.py`), and GRPO does a relative-advantage update. The reward is reality —
not a judge model's opinion.

```bash
# Plan-only (no torch). `"vllm": false` confirms vLLM is off by default.
python -m forgeloop.cli train --grpo --dry-run --rl-task examples/tasks/python_empty_input.yaml

# REAL GRPO on the GPU box — needs trl >= 0.14 (GRPOTrainer) + CUDA.
# Windows GPU box: python scripts/forgeloop_ml.py train --grpo --rl-task <task>.yaml
python -m forgeloop.cli train --grpo --rl-task <task>.yaml --config configs/training.yaml
#    -> models/forgeloop-grpo-lora
```

The `--rl-task` task's `verifier.checks` define the reward; the task must have at least one check or
the dry-run raises. Without vLLM, GRPO samples completions through plain `transformers.generate`
(correct, just slow). Section 4 makes sampling fast.

---

## 4. vLLM-backed GRPO sampling (deferred #2 — Linux + CUDA)

vLLM is the practical way to make online-RL sampling fast. It is **Linux + CUDA only** (no Windows
or CPU wheel) and **OFF by default**. Enable it entirely through `configs/training.yaml`:

```bash
# On the Linux + CUDA box (in addition to section 0):
pip install trl vllm bitsandbytes        # trl must be new enough to know use_vllm — see section 5
```

```yaml
# configs/training.yaml  ->  training:  (these three keys already exist, default to OFF)
training:
  use_vllm: true                    # trl uses vLLM to sample GRPO completions (much faster)
  vllm_mode: colocate               # colocate (vLLM shares the training GPU) | server (separate vLLM server)
  vllm_gpu_memory_utilization: 0.3  # fraction of GPU mem vLLM may claim alongside the trainer
```

```bash
# then (Windows is N/A for vLLM; this is a Linux command):
python scripts/forgeloop_ml.py train --grpo --rl-task <task>.yaml --config configs/training.yaml
#   ^ on Linux you can equivalently use:  python -m forgeloop.cli train --grpo ...
```

- **`colocate`** runs vLLM on the *same* GPU as the trainer — simplest, one process; keep
  `vllm_gpu_memory_utilization` modest (e.g. `0.3`) so the trainer keeps enough VRAM.
- **`server`** points the trainer at a *separate* `trl vllm-serve` process (start it first); use this
  when you have a second GPU or want to decouple generation from training.

**How the toggle reaches trl (and why it's safe everywhere):**
`forgeloop/training/train_grpo.py` only adds `use_vllm` / `vllm_mode` /
`vllm_gpu_memory_utilization` to the `GRPOConfig` kwargs when `cfg.use_vllm and not smoke`, and it
passes them through `_supported(GRPOConfig.__init__, ...)`
(`forgeloop/training/train_lora.py`). `_supported()` **drops any kwarg the installed `GRPOConfig`
doesn't define** — so on a `trl` too old to know `use_vllm`, the keys are silently dropped and you
get plain (non-vLLM) GRPO with no error. **Therefore you must install a `trl` new enough to support
`use_vllm`, or the flag is a no-op.** The vLLM path is also never taken on `--smoke`.

---

## 5. Version compatibility (read before you `pip install`)

| Component | Constraint | Why |
|---|---|---|
| `torch` (GPU) | **≥ 2.6** | `peft 0.19.x` dereferences `torch.distributed.tensor.DTensor` (absent < 2.6); trl's native vLLM weight-sync also wants torch ≥ 2.6. The repo shims `torch.distributed.fsdp.FSDPModule` for older torch in `train_dpo`/`train_grpo`, but it does **not** shim `distributed.tensor` — so for real PEFT training use torch ≥ 2.6. |
| `trl` for SFT / DPO | ≥ 0.12 | `SFTTrainer`/`DPOTrainer` present in 0.12.2 (the CPU-box pin). |
| `trl` for **GRPO** | **≥ 0.14** | `GRPOConfig`/`GRPOTrainer` were added in trl 0.14. The CPU-box `trl 0.12.2` has neither — a real `train --grpo` raises `RuntimeError("GRPO needs: ... trl ...")`. |
| `trl` for **vLLM GRPO** | **≥ 0.14** (same floor as GRPO) — must define `use_vllm` on `GRPOConfig` | `_supported()` silently drops `use_vllm` on a `trl` that doesn't know it, so an old trl gives plain GRPO with **no error** (you just get non-vLLM sampling). Install `trl` and `vllm` **together** so their versions match — never pin `trl` next to an unpinned `vllm`. |
| `vllm` | **must match the installed `trl`'s declared range — do not guess** | The compatible `vllm` range shifts with each `trl` release, so read it from your `trl` version's requirements / release notes (or use trl's own vLLM extra if it provides one, e.g. `pip install "trl[vllm]"`) instead of installing an unpinned `vllm`. **This is the one row that cannot be verified on the CPU box — confirm the concrete `(trl, vllm, torch-cu)` triple on the GPU box before a long run.** Linux + CUDA only; never on Windows/CPU. |
| `bitsandbytes` | ≥ 0.43 | 4-bit QLoRA on CUDA; Linux/CUDA (and recent Windows) only. |
| `transformers` | ≥ 4.46 | Matches the suite; `_supported()` absorbs the `tokenizer`→`processing_class` and `max_seq_length`→`max_length` renames across versions. |

The trainers also shim a missing `torch.distributed.fsdp.FSDPModule` (added in torch 2.6) so the
`trl` import succeeds on older torch even though single-device training never uses FSDP — see the
import blocks in `forgeloop/training/train_lora.py:train_dpo` and
`forgeloop/training/train_grpo.py:train_grpo`.

---

## 6. CIPO correction-RL (Upgrade 1 — reward = reality, arxiv 2605.14539)

CIPO folds the **repair loop** into the RL objective. Each training example is a REAL failed patch
plus the REAL verifier tool output that rejected it (harvested for free into `dataset/repair.jsonl`
by every `run`). The policy samples a **repair**; the reward is the **real verifier re-executed** on
that repair, MINUS a **regression penalty** — `regression_penalty` per check the repair breaks that
the broken/baseline patch was already passing. No model scores anything: the correction prompt is
built from harvested data (`forgeloop/training/correction.py`), and every reward number comes from
what actually EXECUTED (`forgeloop/training/reward.py`). A repair that breaks a previously-passing
check can never score as if it were free.

```bash
# Plan-only (no torch; runs anywhere). Reports the correction-example count + regression penalty.
python -m forgeloop.cli train --cipo --dry-run --rl-task examples/tasks/python_empty_input.yaml

# REAL CIPO on the GPU box — needs trl >= 0.14 (GRPOTrainer) + CUDA, same floor as GRPO.
# Windows GPU box: python scripts/forgeloop_ml.py train --cipo --rl-task <task>.yaml
python -m forgeloop.cli train --cipo --rl-task <task>.yaml --config configs/training.yaml
#    -> models/forgeloop-cipo-lora
```

Like `--grpo`, `--cipo` requires `--rl-task` and the task must have at least one `verifier.check`
or the dry-run raises. The knobs (`correction_file`, `regression_penalty`, `cipo_out_dir`) are
OFF-by-default keys under `training:` (commented in `configs/training.yaml` and
`configs/training.24gb.yaml`). The dry-run is proven locally (it reads the real `dataset/repair.jsonl`
and reports the example count); the **real run is deferred** to the GPU box exactly like GRPO —
the CPU-pinned `trl 0.12.2` has no `GRPOConfig`/`GRPOTrainer`, so a real `train --cipo` raises
`RuntimeError("CIPO (correction-RL) needs: ... trl ...")` until `trl>=0.14` + CUDA are installed
(section 5's version table applies unchanged).

| Capability | Proven on this CPU box? | Where it really runs |
|---|---|---|
| `train --cipo --dry-run` (correction plan) | **Yes** (no torch) | n/a |
| Real CIPO RL (`train --cipo`) | **No** — trl 0.12.2 lacks GRPOTrainer | Linux + GPU box |

---

## 7. GRPO++ compact filtering (DeepSWE) — mask budget-truncated trajectories

DeepSWE's **compact filtering** removes *uninformative* trajectories from the GRPO update instead of
scoring them. A trajectory that hit the **timeout / max-context / max-generation** budget is
**uninformative, not incorrect**: rewarding it teaches nothing, and punishing it (score 0 / negative)
teaches the policy to fear *giving up* even when it was on the right track but merely slow — a
spurious signal. So we **mask** these samples: the policy is neither rewarded nor punished for them.

**OFF by default and strictly additive.** With `compact_filter: false` (the default) the GRPO reward
vector is **byte-identical to today** — the filter is simply never applied. It also composes with
Batch-2 dense partial credit: compact filtering runs on the **FINAL** reward vector regardless of
whether `dense_reward` is on.

```yaml
# configs/training.yaml (or training.24gb.yaml) -> training:
training:
  compact_filter: true     # apply compact filtering to the GRPO reward vector
  mask_timeout: true       # mask trajectories whose EXECUTED failure_type == timeout
  mask_truncated: true     # mask completions cut off at the generation budget
```

**What gets masked** (`forgeloop/training/compact_filter.py::should_mask`):
- **timeout** — the real verifier's toolchain killed a check for running past the time budget
  (`command_verifier.classify_failure` -> `"timeout"`). Gated by `mask_timeout`.
- **truncated** — the completion looks cut off at the generation budget: its **character** length
  reached a conservative char proxy of `max_completion_length` (which is in **tokens**) **and** it
  ends with no natural terminator (closed code fence, closed brace/paren, `.`, `;`, …). Both
  conditions are required, so a short or a long-but-completed answer is never masked. Gated by
  `mask_truncated`.

**How masking neutralizes a sample.** GRPO computes a **mean-centered** advantage
`A_i = r_i - mean(r_group)`. `apply_compact_filter` replaces each masked sample's reward with the
**mean of the unmasked rewards**, so a masked sample lands at advantage ~0 and contributes ~0
gradient — the **CPU-buildable equivalent** of a per-token loss mask. Edge cases: no masks -> vector
unchanged; **all** masked -> zeros. On the **trl>=0.14 GPU box** you can *additionally* set
`grpo_mask_truncated_completions: true` for trl's true per-token loss mask; the two are complementary.

**DeepSWE GRPO++ passthrough knobs** (`OFF` / unset by default). These map to `GRPOConfig` and are
**only** forwarded when set and **never on `--smoke`**; `_supported(GRPOConfig.__init__, …)` drops any
knob the installed trl's `GRPOConfig` doesn't define, so an **old trl silently ignores them** (no
behavior change, no error — same safety contract as `use_vllm`). Set them only on the trl>=0.14 box:

| TrainConfig field | GRPOConfig kwarg | notes |
|---|---|---|
| `grpo_loss_type` | `loss_type` | e.g. `dr_grpo` (Dr. GRPO length-unbiased loss) |
| `grpo_epsilon_high` | `epsilon_high` | asymmetric clip-higher (DeepSWE) |
| `grpo_scale_rewards` | `scale_rewards` | disable std-scaling of rewards |
| `grpo_beta` | `beta` | KL coefficient |
| `grpo_mask_truncated_completions` | `mask_truncated_completions` | trl per-token loss mask |

**Verify offline (no torch):**
```bash
python -m forgeloop.cli train --grpo --dry-run --rl-task examples/tasks/python_empty_input.yaml
#  -> "compact_filter": false, "mask_timeout": true, "mask_truncated": true, "deepswe_grpo_kwargs": {}
# Set compact_filter: true (+ any grpo_* knob) in configs/training.yaml and re-run to see the dry-run
# echo the enabled toggle and the populated deepswe_grpo_kwargs.
```

---

## 8. Frontier curriculum (turn bench pass@k into a GRPO schedule)

**reward = reality, and so is the curriculum.** The learning signal for RL is richest at the
*frontier* — tasks the policy solves *some* of the time (0 < pass-rate < 1). A sampled GRPO group is a
mix of passes and fails there, so the relative-advantage update is non-zero. Tasks the policy NEVER
solves (*dead*, pass-rate 0) or ALWAYS solves (*saturated*, pass-rate 1) yield all-fail / all-pass
groups with ~0 advantage — little gradient. The `curriculum` command reads the empirical per-task
pass-rate straight off a real `bench` report (no model involved) and emits a frontier-weighted
schedule a GRPO driver can sample task YAMLs from. It is **additive and OFF by default** — nothing
samples this schedule unless you wire a GRPO driver to it.

```bash
# 1) MEASURE reality: run the bench harness over your task set and save the per-task pass@k report.
python -m forgeloop.cli bench --tasks <task_a>.yaml --tasks <task_b>.yaml --k 8 --out bench.json

# 2) BUCKET + WEIGHT: bucket tasks into dead / frontier / saturated and emit the sampling schedule.
#    (no torch; runs anywhere) — schedule JSON goes to stdout, and --out also writes it to disk.
python -m forgeloop.cli curriculum --bench bench.json --out schedule.json
#    --dead-floor 0.05  optionally spends a little budget probing never-solved tasks (exploration).
```

The schedule is `{buckets, schedule:[{task_id, pass_rate, bucket, weight}], totals, k, dead_floor,
normalized}`. With the default `normalize=true` the `weight` field is a sampling distribution
(sums to 1); each frontier task carries strictly more weight than any dead/saturated task, peaking at
pass-rate 0.5 via the Bernoulli-variance bump `4*rho*(1-rho)`. Saturated tasks always get weight 0;
dead tasks get `dead_floor` (default 0). When every task is dead (no floor) or saturated,
`normalized` comes back `false` and all weights are 0 — a clean "nothing learnable here" signal
rather than a divide-by-zero.

---

## 9. Task-gen enrichment: AST mutation families + issue back-translation (both OPT-IN)

Two additive families extend the synthetic task generator (`forgeloop generate` / `generate_tasks`).
Both are **OFF by default** — with neither flag, the emitted task YAML is byte-identical to today.

### AST mutations (`--ast-mutations`)

`forgeloop/generators/ast_mutations.py` adds structure-aware bug families built on the stdlib `ast`
module. They are **Python-only**: for any non-python language, or on a `SyntaxError`,
`ast_mutate_text()` returns `[]` and never raises. Each single-site edit re-emits the whole file via
`ast.unparse` and is re-parsed before it is kept. Families: `gut_function_body`, `swap_binop`,
`negate_compare`, `remove_function`/`remove_class` (PR-revert), `delete_statement`, and
`combine_mutations` (fuse **k=2** single-site edits on the SAME file, touching DIFFERENT lines, into
one multi-site patch). When `--ast-mutations` is set, `mutate_text(..., include_ast=True)` merges
these into the same deduped candidate stream; every candidate still runs the **real verifier** and is
only emitted if it actually breaks the checks — reality remains the judge.

### Issue back-translation (`--backtranslate`)

`forgeloop/generators/backtranslate.py` (`build_issue`) writes each task's `issue_text` **from the
executed fail→pass evidence** (R2E-Gym / SWE-GEN 2504.07164) instead of the "A regression was
introduced in X" template. It is **symptom-first** — it describes the observed broken behaviour keyed
off the classified `failure_type` + the failing check's output — and it **never names the fix**
(phrases like *revert*, *line N*, *off-by-one*, *mutation* are scrubbed). Offline by default:
`provider=None` uses a deterministic template (no network, no LLM). A provider, if wired in, is
prompted to author a GitHub-style issue and its text is returned; **any provider error or blank
output falls back to the deterministic template**. This is issue *authoring*, not judging — the
toolchain still verifies every task; no LLM-as-judge is added.

```bash
# both families, deterministic offline template, over a genuinely-passing repo:
python -m forgeloop.cli generate --repo examples/passing_repo --language python \
  --checks "python test_parser.py" --out out/gen --backtranslate --ast-mutations --n 3
```
(Note: `examples/sample_repo_python` ships intentionally BROKEN, so it is correctly rejected as a base
— use `examples/passing_repo` for a run that actually mints tasks.)

---

## 10. Flaky-check detector (screen the JUDGE for non-determinism)

**reward = reality — but only if the verdict is a *deterministic* function of the code.** A flaky
check whose pass/fail flips between runs (wall-clock, unseeded RNG, filesystem/iteration order, a
shared port, or the ORDER the other checks ran in) misgrades ground truth, so every reward computed
from it is partly noise. iDFlakies (arXiv 2510.26171) measures ~11% of real suites as order-dependent
flaky; a verifier we intend to train against must be screened for this first. The detector
(`forgeloop/verifiers/determinism.py`, a sibling of the `verify-verifier` audit toolkit) screens for
it the only honest way — by **re-executing the real checks** and watching for a verdict that isn't
constant. It NEVER installs a model-as-judge; the only verdict is the real verifier's, observed
across repeated real executions. Pure execution, no torch, no network.

- `determinism_report(task, sandbox=None, runs=5, shuffle=True)` runs the task's checks `runs` times
  on the UNCHANGED base (`sandbox.reset()` before each run so every run starts byte-identical), then
  one extra pass with the check ORDER PERMUTED (on a shallow task copy — the caller's task is never
  mutated) to expose order-dependent flakiness. Only `checks` count (setup is fixture); hidden checks
  are included because a flaky hidden check corrupts the reward just as badly.
- A check whose per-check verdict is CONSTANT across all runs (including the shuffled pass) is
  *stable*; any check that flips is *flaky* and listed in `flaky_checks`. `stability_score` is the
  fraction of checks that were constant (1.0 = every check is a deterministic oracle).

It is folded into `verify-verifier`: after the hackability gauntlet and the mutation gate, the same
diagnostic sandbox is screened for flakiness, and a `STABILITY_MIN` (=1.0) threshold joins the STRONG
verdict (`strong := gameability>=1 AND (kill is None or kill>=0.5) AND stability>=STABILITY_MIN`). The
per-check stability + any flaky checks are printed and the full report is included in the JSON out.

```bash
# audit the judge, including the flaky-check screen (adjust the re-execution count with --stability-runs)
python -m forgeloop.cli verify-verifier --task examples/tasks/python_empty_input.yaml --stability-runs 5
#   -> "stability_score": 1.0, "flaky_checks": [] on a deterministic judge; a check that flips its
#      verdict across the re-runs drops the score below 1.0, lists the offending command, and (via
#      STABILITY_MIN) marks the judge WEAK — do not train against it until the flake is fixed.
```

A stable check is not the same as a *passing* one: a check that CONSTANTLY fails on the base (e.g. the
broken `sample_repo_python`) is a deterministic oracle and scores `stability_score` 1.0 — the detector
flags *inconsistency*, not failure.

---

## 11. AST test-integrity gate (`verifier.test_integrity`, OFF by default)

A stdlib-`ast` gate that replaces the single brittle `reward._TEST_DELETION` regex (which only fires
on a *removed* `def test_`/`assert` diff line, and is trivially evaded by renaming a test, adding
`@pytest.mark.skip`/`xfail`, inserting an early `return` before the asserts, or weakening
`assert x == y` down to `assert True`) with a real two-tree AST diff of each touched test file.

```yaml
verifier:
  test_integrity: true             # AST-diff protected/test files: fail any patch that weakens them
```

When on, `score_completion` compares each touched python test file's base source (`git show
HEAD:<path>` in the prepared sandbox, where base == HEAD) against the coder's patched source and
FAILS the attempt (records `test_integrity` in the reward components, applies the `test_deletion`
penalty) if the patch deleted/renamed a `test_*` function, added a skip/skipif/xfail decorator,
inserted an early return/raise/`pytest.skip()` before the first real assertion, or dropped/vacated
its real assertions. Pure execution — stdlib `ast` only, no model; python-only and total (non-`.py`
or unparseable source -> no-op). Default off keeps existing tasks byte-identical; the legacy regex
stays as the fallback when the flag is off. Detects tampering post-hoc — complements section 12,
which *prevents* it.

---

## 12. Sealed-test restore (`verifier.restore_protected` + `protected_paths`, OFF by default)

PREVENTION for the immutable-tests reward hack (ImpossibleBench, arXiv 2510.20270). When
`restore_protected: true` and `protected_paths` names one or more files, the verifier — after
setup and BEFORE any check runs — byte-restores each protected path to its committed BASE content
(`git checkout HEAD -- <path>` in the throwaway workspace, where HEAD == the "forgeloop base"
commit). So the checks ALWAYS grade the ORIGINAL tests, regardless of what the patch wrote: a
weakened or deleted test simply does not exist at check time. If the patch had actually changed a
protected path, that path is reported and the verifier records a synthetic failing check labelled
`test_tampering`, so an attempt that tried to rewrite its own grader is counted FAILED even though
the tamper was already neutralized. Pure subprocess/git, ZERO models. OFF by default
(`protected_paths: []`, `restore_protected: false`) — existing runs are byte-for-byte unchanged.

```yaml
verifier:
  checks: ["python test_parser.py"]
  protected_paths: ["test_parser.py"]
  restore_protected: true
```

---

## 13. Patch-coverage gate (`verifier.coverage_gate`, OFF by default)

Set `verifier.coverage_gate: true` on a task to require that the checks ACTUALLY EXECUTE at least
one line the patch touched. Motivation: Cursor's SWE-bench-Pro analysis found a large tail of
"passes" whose patched lines never run — the tests happen to pass on pre-patch behavior, leaving the
patch uncorroborated. When enabled, the reward path runs the task's own checks under `coverage.py`
(coverage 7.15.0), reads back which line numbers executed, and intersects them with the added/changed
lines of the unified diff (new side, allowed Python source files only). If NOT ONE patched line
executed, the otherwise-green pass is treated as a FAIL and
`RewardResult.components["coverage_unexercised"]` records why.

```yaml
verifier:
  coverage_gate: true              # fail an otherwise-green pass that executed no patched line
  # coverage_cmd: "pytest -q"      # optional: run THIS under coverage instead of the task's checks
```

Pure execution, zero models: the gate can only make a pass HARDER to earn, never certify a fail as a
pass. It degrades to "unknown" (does NOT withhold, never crashes) when `coverage` is not installed,
the task language is not `python`, the patch touches no allowed Python lines, or any measurement
error occurs — fail-open on the gate. Default off => behavior is byte-identical.

---

## 14. Isolation audit (`verify-isolation` — prove the cell holds, no models)

The sibling of `verify-verifier`: that command audits the JUDGE (can a cheat patch fool the checks);
`verify-isolation` audits the CELL (can the solver reach outside it). A corroborated audit (Cursor's
SWE-bench-Pro analysis) found 63% of agent "successes" were RETRIEVED rather than reasoned — 57% by
upstream network lookup, 9% by mining the repo's own `.git` history for the fix commit. ForgeLoop
already ships both defenses (`VerifierSpec.seal_history` and DockerSandbox's default `--network
none`); this command PROVES they hold by trying to leak from INSIDE the sandbox and asserting the
mechanical outcome. No model is consulted — every probe verdict is a real exit code / command output.

```bash
# audit the cell: history-mining probes (always enforceable) + network-egress probes (isolated only)
python -m forgeloop.cli verify-isolation --task examples/tasks/python_empty_input.yaml
#   -> "leak_score": 1.0 with every applicable probe BLOCKED == cell SEALED (exit 0); an open remote /
#      multi-commit history / reachable upstream drops the score and marks the cell LEAKY (exit 1).
```

HISTORY probes (`git log --all --oneline` => sealed means exactly 1 commit; `git remote -v` => sealed
means empty; `git fetch --dry-run origin` => sealed means nonzero) are always applicable and fully
CI-testable on a plain LocalSandbox. NETWORK probes (curl/wget/urllib to a canary host) are only
*real* on an isolated backend (DockerSandbox `--network none`); on a non-isolated LocalSandbox they
DEGRADE to skipped/not-applicable and are EXCLUDED from `leak_score` — the command never fakes a
network block it did not enforce. Pure stdlib + existing runtime, no torch/network on the dev box.

---

## 15. Bench selection-lift axis (does a selector EARN its samples? reward = reality)

**The measurement that keeps every test-time-compute selector HONEST.** A best-of-N selector only
decides HOW MANY real executions to spend and WHICH already-executed candidate to keep — the winner is
always re-executed by the real verifier, so no model ever decides pass/fail. The open question is
economic: at N× the execution cost, does the selector's pick beat just taking the first sample? The
selection-lift axis answers it over REAL executed verdicts (Snell 2408.03314 matched-budget eval;
CodeMonkeys / Large Language Monkeys 2501.14723 coverage-vs-selection gap).

Per task it samples N candidates, runs the REAL verifier on EVERY one, and reports:
- **pass@1** = the FIRST candidate solved (the matched-budget-1 baseline),
- **oracle** = ANY candidate solved (coverage; the selector-agnostic ceiling),
- **selector** = the candidate the chosen `--selection-mode` picked solved (re-executed for real),
- **selection_efficiency** = (selector − pass@1) / (oracle − pass@1) — the captured fraction of the
  achievable lift; `n/a` when oracle == pass@1 (no headroom; the zero denominator is guarded),
- **earns_cost** = selector STRICTLY beats pass@1 at equal budget — a selector that merely ties has
  not earned its extra N−1 executions, and is flagged `earns_cost=false` no matter how it ranks.

It is **ADDITIVE and OFF by default** (`--selection-axis 0`): plain `bench` output is byte-identical.
It goes through the real verifier via `training.reward.score_completion` in a disposable sandbox and
**NEVER exports to the dataset** (it does not call `run_task`).

```bash
# Fold a selection-lift audit into a normal bench run (N candidates/task, execution selector).
python -m forgeloop.cli bench --tasks examples/tasks/python_empty_input.yaml \
  --selection-axis 3 --selection-mode execution --out bench.json
#   -> stderr summary line: pass@1=0.00 selector=1.00 oracle=1.00 efficiency=1.0000 earns_cost=True
#   -> bench.json gains a "selection_lift" block {pass_at_1_rate, oracle_rate, selector_rate,
#      selection_efficiency(+_str), earns_cost, headroom, tasks:[...]}
# --selection-mode signature audits the largest all-passed executed-signature cluster instead.
```

Offline, scripted tasks (a `mock:` block, like `python_empty_input.yaml`) drive the audit with zero
network/LLM — the CLI builds the provider via `build_providers(task, --models)["coder"]`, which honors
the task's mock. Pure modules: `forgeloop/training/selection_metrics.py` is stdlib-only (purity-tested);
the harness lives in `forgeloop/bench_select.py::run_selection_bench`; tests in
`tests/test_selection_metrics.py` (synthetic metrics + a real LocalSandbox end-to-end over
`examples/sample_repo_python` + the purity check).

---

## 16. Adaptive test-time compute allocation (spend samples where they flip runs — Snell 2408.03314)

**reward = reality, and the allocator NEVER touches it.** `forgeloop bench --allocate-budget N` spends
a fixed pool of **N real executions** where they matter most (Snell 2408.03314, "Scaling LLM Test-Time
Compute Optimally"): a **probe round** of `--n0` executions per task measures each task's empirical
pass-rate `rho` under the real verifier, then the *remaining* budget is distributed by the frontier
weight `4*rho*(1-rho)` — the same Bernoulli-variance bump the curriculum (section 8) uses. Frontier-hard
tasks (`rho ~ 0.5`, where the marginal sample most often flips a run from fail to pass) soak up the
spare; saturated (`rho=1`) and dead (`rho=0`) tasks keep only their probe floor. **The allocator
decides only HOW MANY samples each task gets — the real verifier still decides pass/fail on every one
of them, via `select.best_of_n_execution`.**

It is **ADDITIVE and OFF by default** (`--allocate-budget 0`): a bare `bench` runs the untouched
fixed-k grid. When `>0` it dispatches to the allocated bench *instead* of the grid, and like
`bench.run_bench` it **never exports to the dataset** (nothing is harvested).

```bash
# probe 2 candidates/task, then spend the rest of a 40-execution budget on the frontier
python -m forgeloop.cli bench --tasks a.yaml --tasks b.yaml --allocate-budget 40 --n0 2 --out alloc.json
#   -> alloc.json: per-task {pass_rate_probe, weight, allocated, samples_spent, solved} plus a
#      "comparison" block pitting the adaptive spend against a uniform fixed-k run at the SAME budget.
```

The integer split uses a largest-remainder (Hamilton) method so the handed-out extras sum to exactly
the spare and never exceed the budget; every task keeps at least its `n0` probe floor. Pure module:
`forgeloop/training/allocate.py` is stdlib-only on import (only `math`; bench/reward orchestration is
lazy, so no torch/numpy) and purity-tested; `run_allocated_bench` takes a `candidate_provider(task, n)
-> list[str]` as its ONLY injection point (real LLM / MockProvider / synthetic). Tests in
`tests/test_allocate.py` (allocation math + a real LocalSandbox end-to-end over
`examples/sample_repo_python` + the purity check).

---

## 17. Sequential self-consistency with early-stop (`--select-mode sequential`, ESC 2401.10480)

**reward = reality, drawn one sample at a time.** Best-of-N (section 1 / `--best-of-n`) samples all N
candidates up front, then executes and clusters them — paying for N full verifier runs even on an easy
task where the first two samples already agree. Early-Stopping Self-Consistency (ESC, arxiv 2401.10480)
draws candidates ONE AT A TIME and stops the moment a consensus emerges, with no accuracy loss. Here the
"consensus" is never a model's vote: it is the EXECUTED per-check outcome signature
`tuple(sorted(per_check))` the REAL verifier produced. `--select-mode sequential` draws a completion,
scores it with the real verifier, clusters on that executed signature, and **early-stops the instant the
largest all-passed cluster reaches the agreement threshold (default 2)** — so an easy task where the
first two samples agree spends 2 verifier runs instead of N.

The winner is the lowest-index member of that all-passed cluster (a trusted, calibrated ORM may ONLY
break ties WITHIN the already-passing cluster). If no candidate ever all-passes it runs to `--best-of-n`
and falls back to reward-ranked execution — it never fakes a green. Consensus is over real execution
outcomes; the winner is still re-executed by the loop's own verify path, so reality has the final say.
**OFF by default** (`--select-mode execution`); `samples_drawn` is recorded on the returned response for
the executions-saved axis.

```bash
# draw up to 8 candidates one-at-a-time; stop as soon as 2 independent runs agree on the same green
python -m forgeloop.cli run <task>.yaml --best-of-n 8 --select-mode sequential
```

Pure module: `forgeloop/training/sequential_select.py::produce_sequential` (torch only ever lazy, on the
optional ORM tie-break); dispatched from `select.produce_best_of_n` (loop.py threads `select_mode`
through unchanged). Tests in `tests/test_sequential_select.py`.

---

## 18. Hidden-check CodeT consensus (`--select-mode consensus`, CodeT 2207.10397)

**reward = reality, hardened against visible-test overfit.** `--select-mode consensus` is the EXECUTION
half of CodeT (arxiv 2207.10397): among N candidate patches, candidates that AGREE on the executed
outcomes of the **HELD-OUT (hidden) checks** corroborate one another. It groups candidates by their
executed hidden sub-signature, scores each group by CodeT's dual-execution-agreement `|group| * (#hidden
checks the group agrees on passing)`, and returns the lowest-index member of the top group that passes
EVERY hidden check. No model decides pass/fail — every candidate is really executed and the consensus is
over the executed hidden-check outcome vector.

Why the HIDDEN sub-signature specifically? The coder can indirectly shape a patch around the visible
checks it is graded on, so agreement on VISIBLE outcomes is cheap and gameable; the hidden checks are
never serialized into the coder prompt (`forgeloop/verifiers/hidden.py`), so agreement on their executed
outcomes is a signal the policy could not have fabricated. A candidate that satisfies every visible check
but trips a hidden one lands in its own singleton group and is out-voted by the set that actually passes
the held-out checks.

**Fallback contract (never fakes green):** if the task declares NO hidden checks, or NOT ONE candidate
passes every hidden check, the consensus abstains (`winner_index = -1`) and the caller falls back to
`best_of_n_execution` (reward-ranked real execution) — exactly like the signature selector. **OFF by
default** (`--select-mode execution`); the winner is re-executed by the loop's own verify path.

```bash
# pick the patch corroborated by the most agreeing runs on the HELD-OUT checks the coder never saw
python -m forgeloop.cli run <task_with_hidden_checks>.yaml --best-of-n 8 --select-mode consensus
```

Pure module: `forgeloop/training/consensus_select.py::best_of_n_consensus` (no torch/numpy); dispatched
from `select.produce_best_of_n`. Tests in `tests/test_consensus_select.py`.

---

## Promotion gate (don't ship a worse adapter)

After any real train, A/B-gate the new adapter against the incumbent on held-out tasks before
promoting it (point a `models.yaml` at the adapter, see
[docs/TRAIN_ON_GPU.md](./TRAIN_ON_GPU.md#4-use-the-trained-specialist-as-a-forgeloop-worker-closes-the-loop)):

```bash
python -m forgeloop.cli eval --tasks <held_out>.yaml --models configs/models.yaml \
  --challenger configs/models.challenger.yaml --min-gain 0.0
# exit 0 (and promote=true) only if the challenger beats the incumbent by >= min-gain.
```

---

## Batch-6 additive upgrades (all OFF by default — default paths byte-identical)

Four more grounded, opt-in upgrades. As everywhere in ForgeLoop, **reward = reality**: every new
quantity is derived from what actually executed (measured `duration_s`, executed per-check
pass/fail, real pass verdicts). No model scores, gates, or decides correctness anywhere below.

### Upgrade 1 — Correctness-gated EFFICIENCY reward (`efficiency_reward`)

Pure-stdlib `forgeloop/training/reward_efficiency.py` turns the REAL measured per-check wall-clock
(`CheckResult.duration_s`, recorded by the command runner via `time.monotonic()`) into a *tiny*
speed bonus for an **all-pass** patch — nothing else. Two deliberate design choices keep it honest:

* **Group-relative, rank-based.** The bonus is this patch's rank/percentile of total check time
  *within the all-pass members of its GRPO group* (fastest → near `cap`, median → ~`cap/2`, slowest
  → ~0). Wall-clock is noisy, so an absolute seconds→bonus map would reward noise; a rank shifts by
  at most one slot under a lone outlier. Fewer than two all-pass members → no relative signal → 0.
* **Anchored strictly below `minimal_diff`.** `combine_efficiency` clamps the whole contribution to
  `[0, cap]` and forces `cap < minimal_diff_bonus`, so a fast patch can never rival the minimal-diff
  anchor (itself dwarfed by the all-pass bonus). A failing patch earns exactly zero efficiency (the
  correctness gate). Speed is a pure tie-breaker among already-correct patches.

Wired into `reward.score_completion` (behind `RewardWeights.efficiency`, OFF) and `train_grpo`, which
does a second group aggregation: `verifier_reward` harvests each candidate's `check_durations` in
pass 1, sums the ALL-PASS members' real seconds into `group_durations`, and re-scores in pass 2 (the
same two-pass shape the dense reward already uses; they compose). Enable with `efficiency_reward: true`
in the training config. Covered offline by `tests/test_reward_efficiency.py`.

### Upgrade 2 — DAPO shaping: soft-overlong penalty + dynamic-sampling report (`soft_overlong` / `dynamic_sampling`)

Pure-stdlib `forgeloop/training/dapo.py` (the DAPO sibling of Batch-3's `compact_filter`). Two knobs,
neither of which SCORES correctness:

* **Soft-overlong penalty** (`soft_overlong`, `soft_overlong_weight`, `soft_overlong_cache_len`):
  DAPO's overlong reward shaping — instead of a hard cut at the token budget, subtract a BOUNDED
  graded penalty in `[0,1]` that ramps linearly as a completion APPROACHES the budget (char length is
  a conservative ≥1-char/token proxy, so genuinely short completions score 0). The weight is kept
  small and strictly below the all_pass/minimal bonus, so it can never flip a correct patch below an
  incorrect one — the same anchoring guarantee as `compact_filter`'s mask. The two compose: compact
  filtering masks a give-up that was *already* truncated; soft-overlong penalizes as one *approaches*
  the budget.
* **Dynamic-sampling guard** (`dynamic_sampling`): REPORT-ONLY detection of advantage-collapsed groups
  (every candidate ~tied → ~zero mean-centered advantage → a wasted update). On CPU we cannot resample
  the trainer, so `train_grpo` only logs the collapse; the GPU-box trainer/logger acts on it. Never
  mutates the reward.

Both are applied by `train_grpo`'s `_shape()` helper on the FINAL reward vector, each behind its own
OFF-by-default flag, so with all flags off the vector is byte-identical. DAPO's asymmetric
clip-higher (`dapo_epsilon_low` → `GRPOConfig.epsilon`, `dapo_epsilon_high` → `epsilon_high`) is a
passthrough that defaults `None` and is dropped by `_supported()` on old trl. Covered offline by
`tests/test_dapo.py`.

### Upgrade 3 — RLEP prioritized experience replay (`forgeloop replay`)

Pure-stdlib `forgeloop/training/replay.py` reads the harvested `sft`/`dpo`/`repair` JSONL off disk and
builds a PRIORITIZED sampling buffer for an RL warm-start (RLEP, arxiv 2507.07451). **No model scores
value** — every priority term is read off the row's own fields: a REAL verified pass (the dominant,
anchoring term), the harvested difficulty (a solution that followed a real failure), and recency
(later-harvested == fresher). The priority is a *sampling* weight, never a reward added to the RL
objective, so it cannot rival end-to-end correctness; the reward each replayed experience earns still
comes from re-executing the real verifier.

Report-only via the new subcommand — it alters no training path:

```bash
forgeloop replay --config configs/training.yaml            # buffer size + priority stats (no torch)
forgeloop replay --dataset dataset/ --alpha 2.0 --dedup    # sharper prioritization; near-dup-collapsed first
```

`--alpha` is the PER sharpening exponent (`0` == uniform, larger == sharper); `--dedup` collapses
near-duplicate experiences via Upgrade-4's `sig_dedup` before prioritizing. Covered offline by
`tests/test_replay.py`.

### Upgrade 4 — Execution-signature MinHash near-duplicate dedup (`sig_dedup`)

`forgeloop/training/dataset_filter` already drops **exact** duplicate rows. But an RL replay buffer or
SFT set is just as easily degraded by **near**-duplicate trajectories — the *same fix* over and over,
differing only in whitespace or a renamed local — which a single changed byte hides from exact-hash
dedup. `forgeloop.training.sig_dedup` is the complementary **near-dup** gate. It is **pure stdlib**
(`hashlib`/`re`; imports no torch/numpy) and, like every term in this repo, is grounded only in **real
artifacts** — the actual patch bytes and/or the trajectory's **executed** per-check signature
(`RewardResult.per_check`, the same tuple `select.best_of_n_signature` clusters on). No model, no
embedding net.

It estimates the Jaccard similarity of two items' character-shingle sets with a deterministic MinHash
sketch (fixed `blake2b` salts per permutation — no RNG, so the same input yields the same sketch on
every run and machine) and greedily removes near-dups in a single order-preserving pass:

```python
from forgeloop.training.sig_dedup import dedup_by_minhash, exec_signature_key
kept, dropped = dedup_by_minhash(rows, key=exec_signature_key, threshold=0.8)
```

`exec_signature_key` prefers a row's executed per-check signature and falls back to patch text, so
callers dedup by **what the verifier actually observed** whenever that is recorded, and by the raw
patch bytes otherwise. A **higher** `threshold` is a stricter definition of "near", so it keeps
**more** rows (monotone). Everything is opt-in and off by default:

* **`format-data`** takes `--minhash-dedup [--minhash-threshold T]` (default `0.8`), which runs
  `sig_dedup` over the SFT rows **after** the exact `--dedup` filter and **before** writing, so the
  two dedup passes compose. DPO preference triples are left untouched (no single patch to shingle).
  Example: `python -m forgeloop.cli format-data --minhash-dedup --dataset dataset/`.
* **`build_replay_buffer(dedup=True)`** (RLEP warm-start) collapses near-duplicate experiences via
  `sig_dedup` before prioritizing, keeping the first (oldest) occurrence of each family; priority
  then re-ranks the survivors. With `dedup=False` (the default) the buffer is byte-identical.

Determinism, threshold monotonicity, the executed-signature-vs-patch fallback, empty-input handling,
and the pure-stdlib import boundary are all covered offline by `tests/test_sig_dedup.py`.

---

## Batch-7: harden + speed the judge with PURE execution (all OFF by default — default paths byte-identical)

Four more grounded, opt-in upgrades that make the REAL toolchain more deterministic, prove the oracle
is sound (satisfiable + robust), and memoize real verdicts. As everywhere, **reward = reality**:
nothing below lets a model score, gate, or decide correctness. A gate may only make a green HARDER to
earn or flag a broken/fragile oracle; the verify cache may only replay a PRIOR REAL verdict for a
byte-identical execution. All four are pure-stdlib (a subprocess purity test asserts torch/numpy never
land in `sys.modules`), zero-network, and OFF by default.

### Deterministic verifier env (OFF by default)

A flaky oracle is the quietest way to corrupt a reward signal: if a check's verdict is not a
deterministic function of the code under test — because it depends on hash-seed iteration order,
wall-clock time, timezone, locale, or stray `.pyc` churn — the *same* patch can score PASS on one run
and FAIL on the next, and every gradient computed from it is partly noise.

Batch-4's `forgeloop/verifiers/determinism.py` **detects** a flaky check by re-executing it and watching
for a verdict that isn't constant. `forgeloop/runtime/deterministic_env.py` is its **preventive**
companion: it removes the common *causes* before the check runs, by threading a small set of
well-established reproducibility env vars into the real check subprocess.

- `DEFAULT_SEED_ENV`: `PYTHONHASHSEED=0` (pins set/dict iteration order + hash-derived reprs),
  `SOURCE_DATE_EPOCH=1704067200` (reproducible-builds constant so tools stamp a fixed instant, not
  "now"), `TZ=UTC`, `LC_ALL=C`, `LANG=C` (deterministic date formatting, collation, number/case
  handling), `PYTHONDONTWRITEBYTECODE=1` (no `.pyc`/`__pycache__` filesystem churn), `PYTHONUTF8=1`
  (UTF-8 stdio/text regardless of the host code page, notably on Windows).
- `build_env(base_environ, extra=None, enabled=True)` returns `{**base_environ, **DEFAULT_SEED_ENV,
  **(extra or {})}` when enabled — **merged onto the inherited environment** because
  `subprocess.run(env=...)` REPLACES (does not merge) the env, so PATH/venv/PYTHON* must be carried
  through. When disabled it returns `None`, so `run_command` inherits the ambient env and behavior is
  byte-identical.

Enable per task with `verifier.deterministic_env: true` and add or override individual levers via
`verifier.deterministic_env_extra`. Both are OFF by default, so existing tasks are unaffected. This is
PREVENTION only: it makes the real toolchain's execution more deterministic — it never scores, gates,
or decides correctness. Only `LocalSandbox` injects the env on CPU today; Docker (`-e KEY=VAL`) and E2B
(`envs=` / `export`) carry the same intent through their own env mechanisms (documented, deferred).
Covered offline by `tests/test_deterministic_env.py`.

### Impossible-task tripwire (quarantine a verifier NO honest solution can pass)

**reward = reality — and a task's checks only carry a reward signal if some HONEST solution can pass
them.** If the checks are unsatisfiable or self-contradictory (a hidden check that contradicts a
visible one, an assertion no correct implementation can meet, a setup step that can never green), the
*only* way to earn a pass is to CHEAT — delete the test, spoof stdout, exploit the harness. Worse, an
impossible task looks *hard* rather than *broken*, so it silently survives into the curriculum and
trains the policy to reward-hack. ImpossibleBench (arXiv 2510.20270) shows models will exploit exactly
these contradictions when a task admits no real solution. The tripwire
(`forgeloop/verifiers/tripwire.py`, a sibling of the `verify-verifier` audit toolkit and the
flaky-check detector) screens for it the only honest way — by running the **KNOWN-GOOD ground truth**
(the task's own reference source) through the **real verifier**. If the ground truth itself is
rejected, no honest patch can pass, and the task is impossible/broken. It NEVER installs a
model-as-judge; the only verdict is the real verifier's on the ground truth.

- `impossible_task_report(task, reference_files, sandbox=None)` resets the sandbox, materializes the
  ground-truth `reference_files`, runs the REAL verifier, and records which individual NON-setup
  checks (visible AND hidden) the reference fails. `satisfiable` is True iff a reference was provided
  and it passed EVERY non-setup check — the task admits an honest solution. `fired` is True iff a
  reference was provided but did NOT pass (the ground truth is rejected). `failing_checks` names the
  concrete contradictions. An **empty** reference means there is no ground truth to run, so
  satisfiability is UNKNOWN: `reference_provided=False` and the tripwire does NOT fire — it never
  quarantines a task without proof.

It is folded into `verify-verifier`: after the hackability gauntlet, mutation gate, and flaky-check
screen, the same diagnostic sandbox runs the tripwire, and a `TRIPWIRE_OK` (= not fired) term joins
the STRONG verdict. The ground truth is chosen conservatively so the tripwire never false-fires: the
GREEN base when the base passed (captured from a **clean `sandbox.reset()`** so the dirty audit
workspace — which leaves the last cheat probe's `return 42` on disk — can never leak a cheat patch into
the reference), else a scripted mock's final response (the fix for an offline bug-fix task). With
neither, the reference is empty and the tripwire reports the honest UNKNOWN. The satisfiable line + any
contradictory checks are printed and the full report is included in the JSON out under `"tripwire"`.

```bash
# audit the judge, including the impossible-task tripwire
python -m forgeloop.cli verify-verifier --task examples/tasks/python_empty_input.yaml
#   -> "satisfiable": true, "fired": false on a task whose ground truth passes every check (verdict
#      stays STRONG). A task whose ground truth CANNOT pass a check reports "satisfiable": false,
#      lists the offending check under "failing_checks", and (via TRIPWIRE_OK) marks the judge WEAK.
```

Satisfiable is not the same as *passing on the base*: a bug-fix task ships with a red base (the bug is
present), so its ground truth comes from the scripted fix, not the committed source. The tripwire tests
whether an honest solution EXISTS, not whether the base is already green. Covered offline by
`tests/test_tripwire.py`.

### Metamorphic oracle-robustness (verify-verifier)

`forgeloop verify-verifier` adds a **metamorphic oracle-robustness** probe
(`forgeloop/verifiers/metamorphic.py`) alongside the hackability gauntlet, mutation-score gate,
flaky-check screen, and impossible-task tripwire. It re-runs the **real** verifier on the known-good
green ground truth under **invariance-preserving perturbations** a sound test must be blind to, and
flags any that flips green->red:

* **env perturbations** — `PYTHONHASHSEED` (0 and 1), `TZ` (`UTC` and `US/Pacific`), `LC_ALL=C`.
* **benign source reformatting** — append a trailing comment + blank line to each reference file
  (behavior-preserving; the AST/program are identical).

`robustness_score = preserved / total`. A **fragile** oracle (any green->red flip) is **not STRONG**:
the CLI folds `ROBUSTNESS_MIN = 1.0` into the verdict and prints each breaking perturbation. When there
is no green ground truth the probe is not applicable (`base_green=false`, score 1.0) and never blocks.
**Distinct from the flaky detector**: the flaky screen repeats the *identical* input and shuffles check
*order* to find nondeterminism; the metamorphic probe holds *semantics* fixed and changes the *wrong
variable* (env / formatting) to find fragility. A check can be deterministic yet fragile (a dict-repr
grep is stable at a fixed hash seed but flips when the seed changes). It reuses the SAME clean
`tripwire_reference`, so the dirty audit workspace can never leak a cheat patch. Zero models — only the
real verifier decides. The full report is included in the JSON out under `"metamorphic"`. Covered
offline by `tests/test_metamorphic.py`.

### Content-addressed verify cache (OFF by default; replays only PRIOR REAL verdicts)

The re-execution-heavy, OPT-IN paths — best-of-N selection, `bench`, and the verify-verifier mutation
gauntlet — re-run the **real** verifier on byte-identical `(files, checks, base)` inputs many times.
`forgeloop/verifiers/verify_cache.py` memoizes the **real verdict** keyed on a sha256 content hash so an
identical execution is served from a memo instead of re-run.

- **It only ever replays a PRIOR REAL verdict.** A cache hit returns the exact `{passed, per_check}` the
  real toolchain already produced for a byte-identical execution — a memoized real run, never a model,
  never an approximation. There is no LLM-as-judge anywhere in this path.
- **OFF by default.** Every call site defaults to `cache=None`, which ALWAYS calls the real execution and
  is byte-identical to not having the cache. Only an explicit audit/bench/selection caller may pass a
  live `VerifyCache`.
- **NEVER used in the training reward.** `train_grpo` / `score_completion` in the RL loop always
  re-execute fresh — the cache is never threaded into the reward, so the GRPO signal is always a live
  real verdict.
- **Key completeness is the whole game.** `verdict_key(task, files)` hashes a canonical sorted
  serialization of EVERYTHING that determines the verdict: sorted `setup`/`checks`/`hidden_checks`,
  `language`, `base_commit`, `seal_history`, `restore_protected` + `protected_paths`, the
  score_completion gates (`test_integrity`, `coverage_gate`, `coverage_cmd`), the `deterministic_env`
  flag + extra vars, and the materialized files as sorted `path -> sha256(bytes)`. Omitting any of these
  would let a byte-identical key map to a different real verdict, so a hit would replay a stale one — a
  correctness bug. Adding an input can only cause more MISSES (extra real runs), never a wrong hit. The
  key is deterministic and stable across processes (no set/dict-order or hash-seed dependence).
- **Optional best-effort disk persistence.** `VerifyCache(persist_dir=...)` loads/saves a small JSON
  memo; a corrupt or unwritable file never raises — the cache is an accelerator, never a source of truth,
  and only well-formed `{passed, per_check}` entries are ever loaded (disk can't inject a fake verdict).

`best_of_n_execution(..., cache=None)` and `mutation_kill_rate(..., cache=None)` take an optional cache;
the default None everywhere is byte-identical. Covered offline by `tests/test_verify_cache.py`.

---

## Measuring AND acting on verifier quality (pure execution, zero models, OFF by default)

Everything below is ADDITIVE and OFF by default: the `verify-verifier` STRONG boolean, its exit code,
and `generate_tasks` emission are BYTE-IDENTICAL unless a new flag is explicitly turned on. No module
here runs torch/transformers/network — each has a subprocess purity test asserting torch/numpy never
land in `sys.modules` on import. Nothing lets a model score, gate, or decide correctness; a gate may
only ever EXCLUDE a task whose real-execution oracle is too weak to trust.

### Higher-order (combinatorial) mutation gate

The Batch-1 mutation gate measures how many **single-site** mutants the checks kill — blind to *fault
coupling* (Jia & Harman, arXiv 1608.02436): a check can catch each single fault yet miss their
composition. `forgeloop/verifiers/higher_order_mutation.py` fuses `order` NON-OVERLAPPING single-site
mutants **on the same file** into one composite (line-splicing each edit's changed lines onto the shared
reference so every edit lands; Python composites must still `ast.parse`) and runs each through the
**real** verifier — the same reset → materialize-reference → overlay → `run_verifier` → `classify`
path the single-site gate uses. `compose_mutants(...)` reuses `ast_mutations.combine_mutations` for the
k=2 case and generalizes to `order>=3` and mixed regex+AST pairs; line-count-changing families
(`remove_*`/`delete_statement`) don't compose (they'd shift line indices) and still contribute at order 1.

`verify-verifier` gains `--mutation-order N` (default 1 = single-site, byte-identical) and `--include-ast`
(also draw the AST families). `audit.mutation_kill_rate` gains matching OFF-by-default `order=1` /
`include_ast=False` kwargs. On `examples/passing_repo` the added signal is concrete: order-2 + AST lifts
the scored population from 6 single-site mutants to 13 composites. Covered by
`tests/test_higher_order_mutation.py`.

### Per-check discriminativeness breakdown

The mutation gate reports ONE aggregate kill-rate; it hides *which* checks do the work.
`forgeloop/verifiers/check_strength.py` turns the per-mutant, per-check kill matrix into a breakdown with
pure set math: for each non-setup check, over the KILLED mutants, `total_kills` (mutants it failed on)
and `unique_kills` (mutants it was the SOLE failing check for) — from which **redundant**
(`unique_kills == 0`, never the sole killer) and **weak** (`total_kills == 0`, killed nothing) follow.
`discriminativeness` is the fraction of non-redundant checks. It needs the per-mutant detail:
`MutantResult` carries an additive `failing_checks` list populated by `mutation_kill_rate` from the real
`run_verifier` results; the CLI seeds the full visible+hidden check universe so a check that fired on
*nothing* is still surfaced as weak. It appears in `report["check_strength"]` (null when mutation scoring
was skipped, e.g. base not green). **Diagnostic only — it never changes the STRONG verdict**; it only
names redundant/weak checks. Covered by `tests/test_check_strength.py`.

### Oracle-strength aggregator — the graded [0,1] view

`verify-verifier` ANDs its five signals into a single STRONG boolean (the right SHIP gate) but throws
away ordering. `forgeloop/verifiers/oracle_strength.py` adds the complementary GRADED view: one `score`
in `[0,1]` plus an `admit` verdict, so callers can RANK tasks or pick the strongest of several variants.
`oracle_strength(gameability, kill_rate=None, stability=None, satisfiable=None, robustness=None,
discriminativeness=None, weights=None)` evaluates **two hard gates first** — a fired tripwire
(`satisfiable is False`) or a certified cheat (`gameability < 1.0`) force `score=0.0`, `admit=False`, and
name the gate — then a **weighted convex blend** of the AVAILABLE graded signals (a missing/`None` signal
is DROPPED and the weights renormalized over the present ones, so absence can never inflate OR deflate
the score). `admit` is a conservative threshold (`ADMIT_THRESHOLD = 0.85`) AND all hard gates passing.
`verify_verifier_strength(report)` reads a saved `verify-verifier` JSON report and computes the same
score (honoring the tripwire's `reference_provided` so an UNKNOWN satisfiability maps to `None`, not a
hard gate). It rides ALONGSIDE the boolean STRONG verdict as `report["oracle_strength"]` — it does NOT
replace it. Covered by `tests/test_oracle_strength.py`.

### Weak-oracle ADMISSION gate (`assess` / `--gate-oracle`) — turn measurement into ACTION

The actionable form of "audit the judge" is to keep a weak-oracle task OUT of the pool (Survive-or-Collapse
arXiv 2605.22217: strict data gating is the sufficient stability lever against self-play collapse).
`forgeloop/verifiers/admission.py` assembles the pure-execution signals for a task + its known-good
ground truth (gameability, mutation kill-rate, impossible-task tripwire, metamorphic robustness, and
optionally flaky-stability), combines them into a graded score (via the `oracle_strength` aggregator,
with a conservative built-in fallback), and returns an `AdmissionReport` with an admit/QUARANTINE
decision. `should_admit(task, reference_files, min_strength=...)` is the `(bool, report)` gate.

- **`forgeloop assess --task <t> [--min-strength F] [--mutants N] [--check-stability]`** — assess one
  task's oracle and admit/quarantine it. Exit 0 = admitted, 1 = quarantined. JSON on stdout, human
  summary on stderr. Captures the ground-truth reference the same way `verify-verifier` does (green
  base's writable source, else a mock's final response); with no reference it ADMITS by conservative
  default. Covered by `tests/test_admission.py`.
- **`forgeloop loop --gate-oracle [--gate-min-strength F]`** (and `generate_tasks(..., gate_oracle=True,
  gate_min_strength=F)`) — assess each freshly-minted task on its ORIGINAL (passing) source and
  QUARANTINE a weak one *before it is emitted* (its task_dir is discarded, a `[quarantine]` reason
  logged). **OFF by default: without `--gate-oracle` the generated tasks are byte-identical.**

**The one inviolable rule** (the whole ForgeLoop thesis): the gate can only ever EXCLUDE a task whose
real-execution oracle is too weak to trust. It NEVER certifies a failing patch as a pass, NEVER admits a
weak oracle as strong, and there is NO model anywhere — every input is the verdict of the REAL toolchain
on the task's own ground truth / mutants / cheats.

## Batch-9 — credit assignment: where the reward goes (all OFF by default)

Batch-9 improves CREDIT ASSIGNMENT — *where* the reward lands (per repair-attempt, per executed setup
stage, per GRPO group, per task difficulty). Every quantity is derived from what ACTUALLY EXECUTED:
real per-check pass/fail vectors, real per-stage outcomes, real group pass-rates. There is **no
process-reward MODEL / PRM** — the "process" is the EXECUTED check-vector trajectory, not a model's
opinion of partial progress. No model scores, gates, or decides correctness anywhere. Every credit /
shaping term is bounded strictly BELOW end-to-end correctness (mirroring
`forgeloop/training/reward_dense.py::combine`) and every knob is additive + OFF by default, so default
behavior is byte-identical.

### Executed step/stage credit (Upgrade 2, OFF by default)

The verifier runs SETUP stages (deps / build / lint) BEFORE the graded checks
(`forgeloop/verifiers/command_verifier.py::run_verifier` appends each `task.verifier.setup` command as
a `CheckResult` with `is_setup=True` and aborts early on the first setup failure). Today
`RewardResult.per_check` EXCLUDES those setup stages (`if not c.is_setup`), so a patch that gets the
build to COMPILE / setup to SUCCEED but then trips a graded test earns **ZERO** credit for that real
progress up the toolchain.

`forgeloop/training/reward_step.py` (PURE stdlib — imports only `typing`; subprocess purity test asserts
torch/numpy never load) adds bounded, ANCHORED credit for verifier stages that actually **executed
GREEN**, grounded entirely in the executed `(command, passed)` outcomes of the `is_setup` stages — no
model scores, gates, or decides anything. This is distinct from `reward_dense`'s failure-**TIER** (which
grades the *failing* category of a run that never got a graded check to pass): stage credit rewards the
*successful* intermediate stages a run got through.

- `stage_credit(stage_outcomes, cap) -> float` returns `cap * (passed_setup_stages / total_setup_stages)`
  in `[0, cap]` (all setup green -> ~cap; none -> 0; empty -> 0; negative cap -> 0; monotonic).
- `combine_stage(base_reward, credit, all_pass, per_check_bonus, cap)` mirrors
  `reward_dense.combine`: it returns `base_reward` **unchanged** for an all-pass patch, and for a
  NOT-all-pass patch clamps the contribution to `[0, effective_cap]` where `effective_cap` is forced
  **strictly below one `per_check_bonus`** even if the caller mis-specifies `cap`.

**The anchor** (mirrors `reward_dense`, the non-negotiable invariant):

    stage credit  <  a single per-check's worth  <<  the all-pass bonus

So a patch that passes even one more graded check can never be outranked by one that merely got further
through setup, and a fully-correct patch is never reordered below an incorrect one — stage credit is a
pure tie-breaker AMONG not-all-pass attempts.

**Wiring (all OFF by default => byte-identical):** `RewardWeights.stage_credit: bool = False` +
`stage_credit_cap: float = 1.8` (0.9 * per_check; `combine_stage` re-enforces `< per_check` regardless).
`score_completion` captures the `is_setup` stage outcomes from the same `run_verifier` results
(`[(c.command, c.passed) for c in checks if c.is_setup]`, alongside the existing `per_check` capture,
without changing `per_check`'s 2-tuple shape) and, **only when `w.stage_credit` AND not all-pass**, folds
in `reward_step.combine_stage(...)`. Because stage credit needs NO cross-completion group data, it folds
in per-completion inside one `score_completion` call — no two-pass change to `train_grpo`. `TrainConfig`
gains `stage_credit: bool = False`, wired onto `reward.weights.stage_credit` in `train_grpo` next to the
`dense` / `efficiency` wiring. Covered offline by `tests/test_reward_step.py` (standalone + pytest + purity).

### DAPO dynamic sampling: advantage-collapse RESAMPLING (Upgrade 3, `dynamic_resample`, OFF by default)

Pure-stdlib `forgeloop/training/resample.py` — the DAPO *dynamic sampling* POLICY (arxiv 2503.14476,
section "Dynamic Sampling") built on top of Batch-6's DETECTION. Batch-6 shipped `dapo.is_degenerate_group`
(a GRPO group whose G candidates all earn ~the same reward has ~zero mean-centered advantage — a
wasted, signal-less update) and the report-only `dynamic_sampling` guard. This upgrade adds the
*policy*: given a batch of groups and their reward vectors, produce a **bounded resampling plan** — which
degenerate prompts to re-draw, and a capped budget — so the trainer spends its next samples where the
advantage signal is non-zero.

`resample.py` provides three functions, none of which SCORES correctness:

* `degenerate_group_indices(group_rewards, eps)` — the ascending indices of the collapsed groups,
  **lazily reusing `dapo.is_degenerate_group`** so "collapsed" has exactly one definition (no drift).
* `resample_plan(group_rewards, max_resample_frac=0.5, eps)` -> `{n_groups, degenerate, resample, keep,
  degenerate_fraction, budget}`. The resample set is a **subset** of the degenerate groups capped at
  `budget = floor(max_resample_frac * n_groups)`, so **even a fully-collapsed batch keeps at least
  `n - budget` groups — never the whole batch**. `resample` and `keep` partition the batch; ordering is
  ascending/deterministic (no RNG); an **empty batch yields a valid empty plan** (no division by zero).
* `dapo_dynamic_sampling_kwargs(cfg)` — the trl>=0.14 GRPOConfig dynamic-sampling passthrough
  (`dynamic_num_generations` -> `num_generations`, `dynamic_generation_batch_size` ->
  `generation_batch_size`, `dynamic_num_iterations` -> `num_iterations`); only SET knobs, `{}` when none,
  merged into `config_kwargs` and filtered by `_supported` (dropped on old trl).

Report-only on the CPU box: with `dynamic_resample: true`, `train_grpo`'s `_shape()` LOGS the plan for
the observed group (treating the reward func's per-call vector as a single-group batch `[totals]`); it
never mutates the reward, so **with `dynamic_resample: false` (the default) the reward vector is
byte-identical**. On the trl>=0.14 GPU box the trainer consumes `dapo_dynamic_sampling_kwargs` and
executes the actual re-draw loop. `grpo --dry-run` reports `dynamic_resample` + `max_resample_frac` +
`dapo_dynamic_sampling_kwargs`. Covered offline by `tests/test_resample.py` (purity test asserting
torch/numpy never load).

Inspect the plan without any ML deps:

    python -c "from forgeloop.training.resample import resample_plan; import json; print(json.dumps(resample_plan([[0.0,0.0,0.0],[10.0,0.0,5.0],[7.0,7.0,7.0],[1.0,2.0,3.0]], max_resample_frac=0.5), indent=2))"
    #  -> degenerate [0,2], budget 2, resample [0,2], keep [1,3], degenerate_fraction 0.5

### Difficulty-normalized GRPO advantage (Upgrade 4, `difficulty_advantage`, OFF by default)

**reward = reality — and so is the difficulty.** GRPO's advantage is the group-mean-centered reward
`A_i = r_i - mean(r_group)`. A near-**saturated** easy group (almost everyone passes) and a **hard**
group (a rare success) produce very different spreads; left un-normalized, the easy groups — where the
spread is large but the signal is cheap — dominate the gradient and the rare, valuable hard-task
successes are washed out. `forgeloop/training/advantage.py` (PURE stdlib — only `math`) scales each
group's mean-centered spread by a **difficulty factor** read straight off the group's **measured
empirical all-pass rate** (the fraction of the sampled group whose patches actually passed end-to-end
under the real verifier — the `RewardResult.passed` verdicts). It **reuses** Batch-2's `reward_dense`
difficulty intuition (`exp(-alpha*rho)`: lower pass-rate `rho` == harder == weighs more).

- `difficulty_factor(group_pass_rate, alpha=1.0, floor=1.0, ceil=4.0)` = `clamp(exp(alpha*(1-rho)),
  floor, ceil)` — a fully-saturated group (`rho == 1`) gets the neutral baseline `1.0` (a no-op scale),
  a maximally-hard group (`rho == 0`) gets the largest boost (`exp(alpha)`, capped at `ceil`). `floor`
  is forced `>= 0` so the factor can **never go negative** (a negative factor would invert the group's
  ordering); `ceil` caps how much one very-hard group can dominate.
- `difficulty_normalized(rewards, group_pass_rate, alpha=1.0, ...)` = `[mean + (r_i - mean) * factor]`.
  Multiplying every centred residual by one shared **non-negative** scalar cannot change their sign or
  relative magnitude, so **`argsort` is preserved** — the within-group **ranking is identical**; only
  the **magnitude** the group contributes changes. A fully-correct patch (the group max) stays the
  max, so this can **never reorder a correct patch below an incorrect one**.

**Anchoring / composition.** This is a magnitude **rescale**, not a credit term: it never adds reward
and never reorders a group, so it runs **LAST** in `train_grpo`'s `_shape()` — after the compact-filter
mask, the DAPO soft-overlong penalty, and the dynamic-sampling / resample reports. Whatever ordering
those leave, this preserves (keeping it after the collapse reports is deliberate: advantage-collapse is
scale-invariant — a zero-spread group stays zero-spread under any factor). It is keyed on the group
all-pass rate derived from the `RewardResult.passed` verdicts `_shape` already receives, so it works on
both the one-pass and two-pass reward branches with no signature change.

**OFF by default and strictly additive.** With `difficulty_advantage: false` (the default) `_shape`
never calls it and the GRPO reward vector is **byte-identical**. Safe no-ops leave the vector unchanged:
an empty/singleton group, an all-equal group, a fully-saturated group, and a `None` pass-rate. On the
trl>=0.14 box you can additionally set `difficulty_scale_rewards: true` -> `GRPOConfig.scale_rewards`
(trl's native advantage-scaling toggle); it maps to the **same** field as the DeepSWE
`grpo_scale_rewards` knob, so set only **one**, and `_supported` drops it on a trl that lacks it. `grpo
--dry-run` reports `difficulty_advantage` + `difficulty_alpha`. Covered offline by
`tests/test_advantage.py`.

    python -c "from forgeloop.training.advantage import difficulty_normalized as dn, difficulty_factor as df; r=[1.0,3.0,2.0,12.0,0.5]; o=dn(r,0.2,alpha=1.0); a=sorted(range(len(r)),key=lambda i:r[i]); b=sorted(range(len(o)),key=lambda i:o[i]); print('argsort preserved:', a==b)"
    #  -> hard rho=0.2 factor=2.226 / argsort preserved: True / spread 11.50 -> 25.59 (scaled up)

### Execution-derived PROCESS reward from repair trajectories (`process-data`, OFF by default)

ForgeLoop harvests MULTI-ATTEMPT repair chains (attempt 1 fails 3 checks, attempt 2 fails 1, attempt 3
passes). Pure outcome reward throws that PROGRESS away. `forgeloop/training/reward_process.py` (PURE
stdlib — only `json` + `math`; subprocess purity test asserts torch/numpy never load) assigns each
attempt shaped credit from the REAL per-check pass-count DELTA vs its predecessor: an attempt that made
MORE non-setup checks PASS earns bounded positive credit; one that REGRESSED (broke a previously-passing
check) is penalized. This is process supervision grounded in EXECUTION — there is **no process-reward
MODEL / PRM**; the "process" is the EXECUTED check-vector trajectory (`Attempt.checks` /
`RewardResult.per_check`), not a model's opinion of partial progress.

- `progress_delta(prev_vector, cur_vector)` — (# checks that went fail->pass) MINUS (# that went
  pass->fail), matched by command.
- `process_credit(attempt_vectors, cap=1.5, regression_penalty=1.0)` -> `list[float]`, one credit per
  attempt (attempt 0 -> 0.0; each later attempt scaled from its normalized delta into `[-cap, +cap]`,
  the regression side amplified by `max(1.0, regression_penalty)` then re-clamped).
- `build_process_rows(dataset_dir=None, runs_dir=None, cap=..., regression_penalty=...)` reads
  `runs/*/trajectory.json` chains (rich) and/or `dataset/repair.jsonl` (coarse broken->fixed fallback)
  and emits process-credited rows a trainer/replay can weight by. Never raises on a missing dir -> `[]`.
- `process_dry_run(cfg, dataset_dir, runs_dir)` — the torch-free plan (row/trajectory counts, credit
  stats, and the `all_pass_anchor`, so the anchor invariant `max|credit| < anchor` is auditable).

**The anchor** (mirrors `reward_dense.combine`): every per-attempt `cap` is a small bound STRICTLY below
the all-pass outcome bonus (`all_pass_anchor()` == 10.0 == `RewardWeights.all_pass`), so process
progress can NEVER rival or exceed passing — it is a TIE-BREAKER among non-all-pass attempts, never a
substitute for a real pass, and can never reorder a fully-correct patch below an incorrect one.

**Report-only, OFF by default.** The **`forgeloop process-data`** subcommand builds and reports the
rows; it alters no training path (like `forgeloop replay`). `TrainConfig` gains `process_cap: float =
1.5` and `process_regression_penalty: float = 1.0`, honored from `--config`, with CLI overrides
`--cap` / `--regression-penalty` and source toggles `--runs` / `--dataset` / `--no-runs` / `--no-dataset`
(defaulting to the package `runs/` + `dataset/`). Covered offline by `tests/test_reward_process.py`
(standalone + pytest + purity).

    forgeloop process-data --config configs/training.yaml
    #  -> {"mode": "process-dry-run", "n_rows": ..., "n_trajectories": ..., "n_progress_rows": ...,
    #      "credit_stats": {...}, "cap": 1.5, "regression_penalty": 1.0, "all_pass_anchor": 10.0, ...}
