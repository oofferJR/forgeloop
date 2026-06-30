# Training a real specialist on your RTX 2060

The CPU smoke proved the pipeline. This produces a *useful* specialist by training
**Qwen2.5-Coder-0.5B-Instruct** with **4-bit QLoRA** on your 6 GB mobile RTX 2060.

> Run everything from the project root: `C:\Users\jaabi\Downloads\forgeloop`.
> `$py = ".venv\Scripts\python.exe"` (the isolated training venv created during the smoke).

## 0. Sizing / prereqs
- **GPU**: RTX 2060 6 GB (Turing, cc 7.5) — fine for a 0.5B model in 4-bit (~3–4 GB used).
- **Disk**: need ~4 GB free — the CUDA torch wheel is ~2.5 GB and the model ~1 GB. Check with
  `Get-PSDrive C`. (You had ~24 GB free — OK.)
- Turing supports 4-bit QLoRA + **fp16** (it does *not* do bf16 compute) — the config already
  uses fp16 on GPU, which is correct for your card.

## 1. Swap the venv to CUDA torch + bitsandbytes (one time)
```powershell
$py = ".venv\Scripts\python.exe"
# CUDA 12.1 build (works on Turing). --force-reinstall replaces the CPU torch already there.
& $py -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
& $py -m pip install bitsandbytes
& $py -c "import torch; print('cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
```
Expect: `cuda True | NVIDIA GeForce RTX 2060`.

## 2. Harvest, then format the data
The more verified trajectories you harvest, the better the specialist. Run real tasks (the
shipped demos, generated bug-injection tasks, or ingested ones), then format:
```powershell
& $py -m forgeloop.cli format-data
```
Writes `dataset/train/sft_chat.jsonl` (+ `dpo_pairs.jsonl`).

## 3. Dry-run, then train
```powershell
& $py -m forgeloop.cli train --config configs/training.yaml --dry-run   # sanity: row count + plan
& $py -m forgeloop.cli train --config configs/training.yaml             # the real QLoRA run
```
The LoRA adapter lands in `models/forgeloop-sft-lora/`.

## 4. Use the trained specialist as a ForgeLoop worker (closes the loop)
Point a model key at it in `configs/models.yaml`:
```yaml
models:
  coder:
    provider: hf
    model: Qwen/Qwen2.5-Coder-0.5B-Instruct   # base
    adapter: models/forgeloop-sft-lora         # your trained LoRA
    max_new_tokens: 1024
```
Then solve tasks with it:
```powershell
& $py -m forgeloop.cli run examples/tasks/python_live_wired.yaml --models configs/models.yaml
```

## If you hit CUDA OOM on 6 GB
- Lower `max_seq_len` (1024 → 512) in `configs/training.yaml`.
- Keep `batch_size: 1`; raise `grad_accum` to hold the effective batch size.
- 0.5B 4-bit + LoRA should fit; if it still won't, fall back to a 360M base (e.g. SmolLM2-360M).
- bitsandbytes on Windows needs ≥ 0.43 — if it errors at import, `& $py -m pip install -U bitsandbytes`.

## Reality check
This is a 0.5B model — expect a *modest* specialist, not a frontier coder. The value is the
**loop**: retrain as you accumulate more verified trajectories, and gate promotions with the
A/B eval (so a new adapter only ships if it actually beats the incumbent on held-out tasks).
