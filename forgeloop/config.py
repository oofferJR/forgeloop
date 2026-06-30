"""Project paths and a couple of global knobs. Kept deliberately tiny for the MVP."""
from __future__ import annotations

from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_ROOT.parent

RUNS_DIR = PROJECT_ROOT / "runs"
DATASET_DIR = PROJECT_ROOT / "dataset"
WORKSPACES_DIR = PROJECT_ROOT / "workspaces"
MODELS_CFG = PROJECT_ROOT / "configs" / "models.yaml"

# Cap how much stdout/stderr we keep per command so trajectories stay readable.
MAX_OUTPUT_CHARS = 20_000
