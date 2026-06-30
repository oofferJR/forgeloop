# One-shot GPU training setup for the RTX 2060 (run from the forgeloop project root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_training.ps1
# Swaps the training venv's CPU torch for the CUDA build, adds bitsandbytes, formats the
# harvested data, and does a training dry-run. See docs/TRAIN_ON_GPU.md for the full guide.
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Error "training venv not found at .venv. Create it first: python -m venv .venv --system-site-packages; .venv\Scripts\python -m pip install peft trl datasets accelerate"
    exit 1
}

Write-Host "==> Installing CUDA 12.1 torch (downloads ~2.5 GB) + bitsandbytes ..."
& $py -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
& $py -m pip install bitsandbytes

Write-Host "==> GPU check:"
& $py -c "import torch; print('  cuda', torch.cuda.is_available(), '|', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU VISIBLE'))"

Write-Host "==> Formatting harvested trajectories:"
& $py -m forgeloop.cli format-data

Write-Host "==> Training dry-run:"
& $py -m forgeloop.cli train --config configs/training.yaml --dry-run

Write-Host ""
Write-Host "Ready. Start the real QLoRA run with:"
Write-Host "  $py -m forgeloop.cli train --config configs/training.yaml"
