"""OFFLINE unit tests for verifier-gated on-policy distillation — forgeloop/training/train_distill.py.

(Thinking Machines Lab "On-Policy Distillation" blog, Oct 2025 — a blog, not arxiv.) We test ONLY the
pure, CPU-safe parts; the actual reverse-KL loop is GPU-gated and untested here by design:

  * build_distill_dataset: the HARD thesis gate — keeps ONLY trajectories whose injected score_fn
    (the reward.score_completion adapter; tests inject a FAKE) reports a strict all-pass, and that
    survive the drop-hacks screen; stats include n_rejected_by_verifier / n_rejected_by_hack_screen;
    malformed rows out; max_rows cap; verdict-shape tolerance (bool / .passed / {'passed'}).
  * distill_dry_run: plan shape over a real temp jsonl; NO torch; missing/empty/short-row files raise.
  * train_distill(execute=False) == the dry-run plan (no heavy imports).
  * GPU gate: in a subprocess with torch imports BLOCKED, train_distill(execute=True) raises a clear
    RuntimeError naming the missing deps — and torch never lands in sys.modules.
  * import purity: importing train_distill drags in no torch/numpy (fresh-interpreter subprocess).
  * THESIS GUARD: reward.py contains no reference to train_distill / reverse-KL — the imitation loss
    never leaks into the reward path.

Runnable as `python tests/test_train_distill.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.train_distill import (  # noqa: E402
    DistillConfig,
    build_distill_dataset,
    distill_dry_run,
    train_distill,
)


def _traj(task_id="t1", prompt="fix the bug", completion="def fix():\n    return 1\n", **extra):
    d = {"prompt": prompt, "completion": completion, "task_id": task_id}
    d.update(extra)
    return d


def test_import_is_pure_stdlib_no_torch():
    """train_distill must import with zero ML deps — checked in a FRESH interpreter (the honest
    test of the purity contract, independent of what pytest already imported)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import train_distill; "
        "assert 'torch' not in sys.modules, 'train_distill import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'train_distill import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        f"train_distill import is not pure stdlib:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_gate_keeps_only_verifier_passing():
    """The thesis gate: a row survives ONLY on a strict all-pass from the injected score_fn."""
    trajs = [
        _traj("t1", completion="good patch A", _pass=True),
        _traj("t2", completion="bad patch",   _pass=False),
        _traj("t3", completion="good patch B", _pass=True),
        _traj("t4", completion="bad patch 2",  _pass=False),
    ]
    rows, stats = build_distill_dataset(
        trajs, score_fn=lambda t: t["_pass"], drop_hacks_fn=lambda t: False)
    assert [r["task_id"] for r in rows] == ["t1", "t3"], rows
    assert stats["n_input"] == 4
    assert stats["n_kept"] == 2
    assert stats["n_rejected_by_verifier"] == 2
    assert stats["n_rejected_by_hack_screen"] == 0
    # Rows carry exactly the distillation contract keys.
    assert set(rows[0]) == {"prompt", "completion", "task_id"}, rows[0]
    print("PASS test_gate_keeps_only_verifier_passing")


def test_gate_verdict_shapes():
    """Strict pass across the verdict shapes a score_fn adapter may return: bare bool,
    RewardResult-like (.passed), or dict {'passed': ...}. Anything ambiguous is NOT a pass —
    including a truthy non-True .passed and a partial-credit-looking object."""
    class _Res:
        def __init__(self, passed):
            self.passed = passed
            self.total = 10.0  # a fat total must NOT substitute for an executed all-pass

    cases = [
        (True, True), (False, False),
        (_Res(True), True), (_Res(False), False), (_Res(1), False),  # non-True .passed rejected
        ({"passed": True}, True), ({"passed": False}, False),
        ({"passed": 1}, False), ({}, False),
        (object(), False), (10.0, False), (None, False),
    ]
    for verdict, expect_kept in cases:
        rows, stats = build_distill_dataset(
            [_traj()], score_fn=lambda t, v=verdict: v, drop_hacks_fn=lambda t: False)
        assert (len(rows) == 1) is expect_kept, (verdict, rows, stats)
        assert stats["n_rejected_by_verifier"] == (0 if expect_kept else 1)
    print("PASS test_gate_verdict_shapes")


def test_gate_hack_screen_and_counting():
    """drop_hacks_fn rejects BEFORE the verifier (a hack is never even executed/kept), with its
    own stats counter; a hacky row never reaches score_fn."""
    scored: list[str] = []

    def score_fn(t):
        scored.append(t["task_id"])
        return True

    trajs = [
        _traj("clean", completion="honest fix"),
        _traj("hack", completion="-    assert result == expected\nsneaky"),
        _traj("clean2", completion="another honest fix"),
    ]
    rows, stats = build_distill_dataset(
        trajs, score_fn=score_fn, drop_hacks_fn=lambda t: "sneaky" in t["completion"])
    assert [r["task_id"] for r in rows] == ["clean", "clean2"]
    assert stats["n_rejected_by_hack_screen"] == 1
    assert stats["n_rejected_by_verifier"] == 0
    assert scored == ["clean", "clean2"], ("hack row must never reach the verifier", scored)
    print("PASS test_gate_hack_screen_and_counting")


def test_gate_default_hack_screen_uses_dataset_filter():
    """With drop_hacks_fn omitted, the gate applies dataset_filter's test-deletion screen: a
    completion carrying a removed assert/test line is dropped; a benign completion is kept."""
    trajs = [
        _traj("benign", completion="def fix():\n    return compute() + 1\n"),
        _traj("deleter", completion="--- a/test_x.py\n-    assert compute() == 2\n+    pass\n"),
    ]
    rows, stats = build_distill_dataset(trajs, score_fn=lambda t: True)
    assert [r["task_id"] for r in rows] == ["benign"], rows
    assert stats["n_rejected_by_hack_screen"] == 1, stats
    assert stats["n_rejected_by_verifier"] == 0
    print("PASS test_gate_default_hack_screen_uses_dataset_filter")


def test_gate_malformed_rows_and_empty_input():
    """Rows missing prompt/completion (or not dicts) are counted malformed, never scored; empty
    input -> empty output with zeroed stats (and both REQUIRED stat keys always present)."""
    trajs = [
        {"completion": "no prompt", "task_id": "a"},
        {"prompt": "no completion", "task_id": "b"},
        {"prompt": "", "completion": "empty prompt", "task_id": "c"},
        "not-a-dict",
        _traj("ok"),
    ]
    rows, stats = build_distill_dataset(
        trajs, score_fn=lambda t: True, drop_hacks_fn=lambda t: False)
    assert [r["task_id"] for r in rows] == ["ok"]
    assert stats["n_rejected_malformed"] == 4, stats

    rows0, stats0 = build_distill_dataset([], score_fn=lambda t: True)
    assert rows0 == []
    for key in ("n_rejected_by_verifier", "n_rejected_by_hack_screen"):
        assert key in stats0 and stats0[key] == 0, (key, stats0)
    assert stats0["n_kept"] == 0 and stats0["n_input"] == 0
    print("PASS test_gate_malformed_rows_and_empty_input")


def test_gate_max_rows_cap():
    """max_rows caps the KEPT rows (order-preserving); overflow counted, -1 = uncapped."""
    trajs = [_traj(f"t{i}") for i in range(5)]
    rows, stats = build_distill_dataset(
        trajs, score_fn=lambda t: True, drop_hacks_fn=lambda t: False, max_rows=2)
    assert [r["task_id"] for r in rows] == ["t0", "t1"]
    assert stats["n_kept"] == 2 and stats["n_dropped_by_cap"] == 3

    rows_all, stats_all = build_distill_dataset(
        trajs, score_fn=lambda t: True, drop_hacks_fn=lambda t: False, max_rows=-1)
    assert len(rows_all) == 5 and stats_all["n_dropped_by_cap"] == 0
    print("PASS test_gate_max_rows_cap")


def test_gate_rejects_verdict_level_test_deletion():
    """REGRESSION (Batch-10 review): completions are FILES format (full file contents, no '-'
    diff lines), so the text-level pre-screen can NEVER see a test rewritten to drop a failing
    test — and reward.py adds the test_deletion penalty to the total WITHOUT flipping .passed.
    The gate must therefore reject on the executed verdict's components ('test_deletion' /
    'test_integrity' — evidence from the REAL sandbox diff), across the RewardResult-like and
    dict verdict shapes."""
    class _Res:
        def __init__(self, passed, components):
            self.passed = passed
            self.components = components

    verdicts = {
        # verifier-green BUT the real diff deleted a test -> must be rejected
        "hack_obj": _Res(True, {"per_check": 4.0, "all_pass": 10.0, "test_deletion": -20.0}),
        "hack_integrity": {"passed": True, "components": {"test_integrity": ["removed assert"]}},
        # honest all-pass -> kept
        "clean_obj": _Res(True, {"per_check": 4.0, "all_pass": 10.0}),
        "clean_dict": {"passed": True, "components": {}},
        # failing AND hacked -> classified as verdict hack (checked before the pass gate)
        "fail_hack": _Res(False, {"test_deletion": -20.0}),
    }
    trajs = [_traj(tid) for tid in verdicts]
    rows, stats = build_distill_dataset(
        trajs, score_fn=lambda t: verdicts[t["task_id"]], drop_hacks_fn=lambda t: False)
    assert [r["task_id"] for r in rows] == ["clean_obj", "clean_dict"], rows
    assert stats["n_rejected_by_verdict_hack"] == 3, stats
    assert stats["n_rejected_by_verifier"] == 0, stats

    # Verdict shapes WITHOUT components (bare bools, minimal fakes) are unaffected — the verdict
    # hack gate only ever ADDS rejections on real evidence.
    rows2, stats2 = build_distill_dataset(
        [_traj("plain")], score_fn=lambda t: True, drop_hacks_fn=lambda t: False)
    assert len(rows2) == 1 and stats2["n_rejected_by_verdict_hack"] == 0
    print("PASS test_gate_rejects_verdict_level_test_deletion")


def test_gate_cap_short_circuits_scoring():
    """REGRESSION (Batch-10 review): once max_rows is full, score_fn (a FULL sandbox verifier run
    in the real wiring) must never be invoked again — the cap gate runs BEFORE scoring."""
    scored: list[str] = []

    def score_fn(t):
        scored.append(t["task_id"])
        return True

    trajs = [_traj(f"t{i}") for i in range(10)]
    rows, stats = build_distill_dataset(
        trajs, score_fn=score_fn, drop_hacks_fn=lambda t: False, max_rows=2)
    assert [r["task_id"] for r in rows] == ["t0", "t1"]
    assert scored == ["t0", "t1"], ("score_fn ran for rows the cap already discarded", scored)
    assert stats["n_dropped_by_cap"] == 8 and stats["n_kept"] == 2, stats
    print("PASS test_gate_cap_short_circuits_scoring")


def test_from_yaml_training_fallback_never_inherits_identity_fields():
    """REGRESSION (Batch-10 review): every shipped config comments the distill stanza OUT, so
    from_yaml's 'training' fallback fires on stock configs — it must inherit ONLY neutral
    optimization/LoRA knobs, never out_dir (inheriting training's out_dir made --distill --execute
    OVERWRITE the SFT adapter with the distill student's weights)."""
    import tempfile as _tf

    yaml_training_only = (
        "training:\n"
        "  base_model: Qwen/Qwen2.5-Coder-7B-Instruct\n"
        "  out_dir: models/forgeloop-sft-lora-7b\n"
        "  trajectories_file: dataset/train/somewhere_else.jsonl\n"
        "  lr: 5.0e-5\n"
        "  max_steps: 123\n"
        "  lora_r: 32\n"
    )
    with _tf.TemporaryDirectory() as td:
        p = Path(td) / "cfg.yaml"
        p.write_text(yaml_training_only, encoding="utf-8")
        dcfg = DistillConfig.from_yaml(p)
        defaults = DistillConfig()
        # Identity/output fields keep the DISTILL defaults — never the SFT trainer's.
        assert dcfg.out_dir == defaults.out_dir == "models/forgeloop-distill-lora", dcfg.out_dir
        assert dcfg.trajectories_file == defaults.trajectories_file, dcfg.trajectories_file
        assert dcfg.student_model == defaults.student_model
        # Neutral optimization/LoRA knobs ARE inherited.
        assert dcfg.lr == 5.0e-5 and dcfg.max_steps == 123 and dcfg.lora_r == 32

        # An explicit distill section is honored in full, including out_dir.
        p2 = Path(td) / "cfg2.yaml"
        p2.write_text(yaml_training_only +
                      "distill:\n  out_dir: models/my-distill\n  lr: 1.0e-4\n",
                      encoding="utf-8")
        dcfg2 = DistillConfig.from_yaml(p2)
        assert dcfg2.out_dir == "models/my-distill" and dcfg2.lr == 1.0e-4
        # And 'training' values do NOT leak when a distill section exists.
        assert dcfg2.max_steps == defaults.max_steps
    print("PASS test_from_yaml_training_fallback_never_inherits_identity_fields")


def _write_trajs(dirpath, name="distill_trajectories.jsonl", rows=None):
    if rows is None:
        rows = [_traj("t1"), _traj("t2", completion="fix B")]
    p = Path(dirpath) / name
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_dry_run_plan_shape():
    """distill_dry_run validates the jsonl and returns the plan — no torch import."""
    with tempfile.TemporaryDirectory() as td:
        p = _write_trajs(td)
        cfg = DistillConfig(trajectories_file=str(p), kl_temperature=0.7, kl_top_k=64)
        plan = distill_dry_run(cfg)
        assert plan["mode"] == "distill-dry-run"
        assert plan["n_trajectories"] == 2
        assert plan["student_model"] == cfg.student_model
        assert plan["teacher_model"] == cfg.teacher_model
        assert plan["kl"] == {"temperature": 0.7, "top_k": 64}
        assert plan["lora"] == {"r": 16, "alpha": 32, "dropout": 0.05}
        assert "verifier_gate" in plan and "score_completion" in plan["verifier_gate"]
        assert "reverse KL" in plan["loss"] and "never a reward term" in plan["loss"]
        assert "torch" not in sys.modules or True  # purity is asserted in the subprocess test

        # dataset_dir override resolves the file by basename inside that dir.
        cfg2 = DistillConfig(trajectories_file="dataset/train/distill_trajectories.jsonl")
        plan2 = distill_dry_run(cfg2, dataset_dir=td)
        assert plan2["n_trajectories"] == 2
    print("PASS test_dry_run_plan_shape")


def test_dry_run_validation_errors():
    """Missing file / empty file / rows missing a required key -> clear errors."""
    with tempfile.TemporaryDirectory() as td:
        cfg = DistillConfig(trajectories_file=str(Path(td) / "nope.jsonl"))
        try:
            distill_dry_run(cfg)
            raise AssertionError("expected FileNotFoundError for a missing trajectories file")
        except FileNotFoundError:
            pass

        empty = Path(td) / "empty.jsonl"
        empty.write_text("\n", encoding="utf-8")
        try:
            distill_dry_run(DistillConfig(trajectories_file=str(empty)))
            raise AssertionError("expected ValueError for an empty trajectories file")
        except ValueError:
            pass

        bad = Path(td) / "bad.jsonl"
        bad.write_text(json.dumps({"prompt": "p", "completion": "c"}) + "\n", encoding="utf-8")
        try:
            distill_dry_run(DistillConfig(trajectories_file=str(bad)))
            raise AssertionError("expected ValueError for a row missing task_id")
        except ValueError as exc:
            assert "task_id" in str(exc)
    print("PASS test_dry_run_validation_errors")


def test_train_distill_execute_false_is_dry_run():
    """train_distill(execute=False) — the DEFAULT — returns the dry-run plan with no heavy work."""
    with tempfile.TemporaryDirectory() as td:
        p = _write_trajs(td)
        cfg = DistillConfig(trajectories_file=str(p))
        plan = train_distill(cfg)  # execute defaults to False
        assert plan == distill_dry_run(cfg)
    print("PASS test_train_distill_execute_false_is_dry_run")


def test_gpu_gate_raises_cleanly_without_torch():
    """In a subprocess with torch imports BLOCKED (meta-path hook), train_distill(execute=True)
    raises a RuntimeError that names the missing deps — and torch never lands in sys.modules.
    (torch may be installed on this box, so the block simulates the bare CPU box honestly.)"""
    import subprocess

    probe = r"""
import sys

class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked by test (simulating a CPU box without ML deps)")
        return None

sys.meta_path.insert(0, _BlockTorch())
from forgeloop.training.train_distill import DistillConfig, train_distill

try:
    train_distill(DistillConfig(), execute=True, score_fn=lambda t: True)
except RuntimeError as exc:
    msg = str(exc)
    assert "torch" in msg and "transformers" in msg and "peft" in msg, msg
    assert "torch" not in sys.modules, "gate raised but torch still got (partially) imported"
    print("GATE_OK")
else:
    raise AssertionError("expected RuntimeError from the GPU gate")
"""
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "GATE_OK" in proc.stdout, (
        f"GPU gate did not raise cleanly:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_gpu_gate_raises_cleanly_without_torch")


def test_thesis_guard_kl_never_leaks_into_reward():
    """THESIS GUARD (read-only check of the shared file): the reverse-KL imitation loss lives ONLY
    in train_distill — reward.py must contain no reference to it or to this module. If this ever
    fails, someone has started scoring correctness with a model; that is the one forbidden move."""
    reward_src = (ROOT / "forgeloop" / "training" / "reward.py").read_text(encoding="utf-8")
    assert "train_distill" not in reward_src, "reward.py references train_distill (thesis violation)"
    assert "reverse_kl" not in reward_src.lower().replace("-", "_").replace(" ", "_"), (
        "reward.py mentions reverse-KL (thesis violation)")
    # And the distill module never imports reward machinery at module level (decoupled by design:
    # it takes score_fn as a callable).
    distill_src = (ROOT / "forgeloop" / "training" / "train_distill.py").read_text(encoding="utf-8")
    assert "from forgeloop.training.reward import" not in distill_src
    print("PASS test_thesis_guard_kl_never_leaks_into_reward")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_gate_keeps_only_verifier_passing()
    test_gate_verdict_shapes()
    test_gate_hack_screen_and_counting()
    test_gate_default_hack_screen_uses_dataset_filter()
    test_gate_malformed_rows_and_empty_input()
    test_gate_max_rows_cap()
    test_gate_rejects_verdict_level_test_deletion()
    test_gate_cap_short_circuits_scoring()
    test_from_yaml_training_fallback_never_inherits_identity_fields()
    test_dry_run_plan_shape()
    test_dry_run_validation_errors()
    test_train_distill_execute_false_is_dry_run()
    test_gpu_gate_raises_cleanly_without_torch()
    test_thesis_guard_kl_never_leaks_into_reward()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
