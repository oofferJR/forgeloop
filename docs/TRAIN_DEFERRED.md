# Deferred training runbook (needs a GPU / Linux box)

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

## Promotion gate (don't ship a worse adapter)

After any real train, A/B-gate the new adapter against the incumbent on held-out tasks before
promoting it (point a `models.yaml` at the adapter, see
[docs/TRAIN_ON_GPU.md](./TRAIN_ON_GPU.md#4-use-the-trained-specialist-as-a-forgeloop-worker-closes-the-loop)):

```bash
python -m forgeloop.cli eval --tasks <held_out>.yaml --models configs/models.yaml \
  --challenger configs/models.challenger.yaml --min-gain 0.0
# exit 0 (and promote=true) only if the challenger beats the incumbent by >= min-gain.
```
