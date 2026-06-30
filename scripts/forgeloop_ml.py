"""ML entry point — imports torch FIRST, then delegates to the normal CLI.

On some Windows torch builds, torch must be imported before pydantic/numpy or its native DLLs
collide (0xC0000005 access violation when a local HF adapter generates). This shim guarantees
that order. Use it for any command that loads a local model (hf provider) or trains:

    .venv/Scripts/python.exe scripts/forgeloop_ml.py run <task> --models configs/models.hf.yaml
    .venv/Scripts/python.exe scripts/forgeloop_ml.py eval --tasks ... --models configs/models.hf.yaml
    .venv/Scripts/python.exe scripts/forgeloop_ml.py train --config configs/training.yaml

The plain `python -m forgeloop.cli ...` stays fast (no torch preload) for non-ML commands.
"""
import sys
from pathlib import Path

try:
    import torch  # noqa: F401  -- MUST precede forgeloop/pydantic imports on this platform
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
