"""Tests for the Batch-13 GPU runbook deliverables: the FULL training config + the pipeline launcher.

Pure/offline (no torch). Proves: the recommended full recipe loads with its shaping knobs ON and
still ANCHORED below correctness; the pipeline planner produces the right ordered steps with a
torch-free dry-run variant for training; and — the safety invariant — a DRY-RUN never executes a
mutating step (format-data / process-data / replay / a real train). Standalone + pytest-discoverable.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.reward import RewardWeights  # noqa: E402
from forgeloop.training.train_lora import TrainConfig  # noqa: E402

_FULL_CFG = ROOT / "configs" / "training.24gb.full.yaml"
_PIPE = ROOT / "scripts" / "gpu_rl_pipeline.py"


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("gpu_rl_pipeline", _PIPE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # register BEFORE exec so the @dataclass field resolution works
    spec.loader.exec_module(mod)
    return mod


def test_full_config_loads_with_shaping_on_and_anchored():
    cfg = TrainConfig.from_yaml(_FULL_CFG)
    # The recommended, high-confidence subset must be ON.
    for knob in ("dense_reward", "stage_credit", "efficiency_reward", "compact_filter"):
        assert getattr(cfg, knob) is True, f"{knob} should be ON in the full recipe"
    # 7B GPU profile.
    assert "7B" in cfg.base_model and cfg.num_generations >= 8 and cfg.use_vllm is True, cfg.base_model
    # ANCHORS (the whole point): every shaping cap sits strictly below correctness.
    w = RewardWeights()
    assert cfg.efficiency_cap < w.minimal_diff, (cfg.efficiency_cap, w.minimal_diff)
    assert cfg.process_cap < w.all_pass, (cfg.process_cap, w.all_pass)
    print("PASS test_full_config_loads_with_shaping_on_and_anchored")


def test_pipeline_plan_shape():
    mod = _load_pipeline()
    a = argparse.Namespace(rl_task="t.yaml", config="c.yaml", cipo=False, held_out="h.yaml",
                           challenger="ch.yaml", k=5, min_gain=0.0, replay_alpha=1.0)
    steps = mod._plan(a)
    labels = [s.label for s in steps]
    # Ordered: env -> data prep (3) -> audit -> train -> bench -> gate.
    assert labels[0] == "env check"
    assert "format SFT/DPO data" in labels and "prioritized replay buffer" in labels
    train = next(s for s in steps if "train" in s.label.lower())
    assert train.dry_variant and train.dry_variant[-1] == "--dry-run", "train needs a torch-free dry-run form"
    fmt = next(s for s in steps if s.label.startswith("format"))
    assert fmt.mutating is True, "format-data writes files -> must be flagged mutating"
    audit = next(s for s in steps if "audit" in s.label)
    assert audit.mutating is False, "verify-verifier is read-only"
    print("PASS test_pipeline_plan_shape")


def test_dryrun_never_executes_a_mutating_step():
    """Safety invariant: in DRY-RUN the launcher must not shell out any file-writing / training step.
    We stub subprocess.run to record every argv it is asked to run, then assert none is a mutating
    command (format-data/process-data/replay/train WITHOUT --dry-run)."""
    mod = _load_pipeline()
    ran: list[list[str]] = []

    class _Fake:
        returncode = 0

    def _fake_run(cmd, *a, **k):
        ran.append(list(cmd))
        return _Fake()

    orig = mod.subprocess.run
    mod.subprocess.run = _fake_run  # type: ignore[assignment]
    try:
        rc = mod.main(["--rl-task", "examples/tasks/python_empty_input.yaml",
                       "--config", str(_FULL_CFG), "--held-out", "examples/tasks/python_empty_input.yaml"])
    finally:
        mod.subprocess.run = orig  # type: ignore[assignment]

    assert rc == 0, rc
    joined = [" ".join(c) for c in ran]
    # Read-only steps ARE run (doctor / verify-verifier / bench); training is only its --dry-run form.
    assert any("doctor" in j for j in joined), "doctor should run in dry-run"
    assert any("train" in j and "--dry-run" in j for j in joined), "train should run ONLY as --dry-run"
    # No mutating command may have been executed.
    for j in joined:
        assert "format-data" not in j, f"dry-run executed a mutating step: {j}"
        assert "process-data" not in j, f"dry-run executed a mutating step: {j}"
        assert not (j.split(" -m forgeloop.cli ")[-1].startswith("replay") if " -m forgeloop.cli " in j else False), j
        assert not ("train " in j and "--dry-run" not in j), f"dry-run executed a REAL train: {j}"
    print("PASS test_dryrun_never_executes_a_mutating_step")


def test_pipeline_import_is_pure_no_torch():
    import subprocess

    probe = (
        "import importlib.util, sys; "
        f"spec=importlib.util.spec_from_file_location('gpu_rl_pipeline', r'{_PIPE}'); "
        "m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); "
        "assert 'torch' not in sys.modules, 'pipeline import pulled in torch'; print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (proc.stdout, proc.stderr)
    print("PASS test_pipeline_import_is_pure_no_torch")


def main() -> int:
    test_full_config_loads_with_shaping_on_and_anchored()
    test_pipeline_plan_shape()
    test_dryrun_never_executes_a_mutating_step()
    test_pipeline_import_is_pure_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
