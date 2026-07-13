"""OFFLINE integration tests for the Batch-10 loss-recipe + trainer wiring (integrator-owned).

Covers the SHARED-FILE wiring the four Batch-10 builder modules plug into — pure python, no torch:

  * _validate_loss_recipe: the GRPOConfig.scale_rewards SINGLE-OWNER GUARD (grpo_scale_rewards and
    difficulty_scale_rewards both set -> ValueError naming both knobs, raised identically by
    grpo_dry_run and train_grpo BEFORE any heavy import), the Dr.GRPO-x-difficulty_advantage
    double-counting warning, and the GSPO-x-per-token-loss pairing warning (trl issue #3823).
  * GSPO passthrough: ('grpo_importance_sampling_level', 'importance_sampling_level') lives in
    compact_filter._GRPO_PASSTHROUGH, is forwarded only when SET, and is dropped by _supported on a
    GRPOConfig that predates the knob (this box's trl 0.12.2 has no GRPOConfig at all).
  * GRESO wiring (train_grpo.greso_select): OFF by default is a strict no-op (all tasks kept, the
    greso module never imported — proven in a fresh subprocess, which doubles as train_grpo's
    import-purity check); ON selects deterministically under a seed, honors an injected/persisted
    history, and always keeps z==0 tasks.
  * IcePop wiring: the master gate + knobs surface in the grpo_dry_run plan, and the forwarded
    kwargs are INERT (dropped by _supported on any current GRPOConfig signature).
  * The shipped configs/training.24gb.full.yaml loss recipe (Dr.GRPO ON) passes its own validation
    with no warning and owns scale_rewards exactly once.
  * CLI: `forgeloop train --distill` (no --execute) is a DRY-RUN by default.

Runnable as `python tests/test_loss_recipes.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import train_grpo as tg  # noqa: E402
from forgeloop.training.compact_filter import (_GRPO_PASSTHROUGH,  # noqa: E402
                                               deepswe_grpo_kwargs)
from forgeloop.training.train_lora import TrainConfig, _supported  # noqa: E402

TASK = ROOT / "examples" / "tasks" / "python_empty_input.yaml"
FULL_CFG = ROOT / "configs" / "training.24gb.full.yaml"


def test_scale_rewards_single_owner_guard_raises():
    """Both scale_rewards owners set -> ValueError naming BOTH knobs, from the validator, from
    grpo_dry_run, and from train_grpo (which must raise BEFORE any heavy import — the bogus
    task_file proves nothing else ran)."""
    cfg = TrainConfig(grpo_scale_rewards=False, difficulty_scale_rewards=True)
    for fn in (lambda: tg._validate_loss_recipe(cfg),
               lambda: tg.grpo_dry_run(cfg, TASK),
               lambda: tg.train_grpo(cfg, task_file="does/not/exist.yaml")):
        try:
            fn()
        except ValueError as exc:
            msg = str(exc)
            assert "grpo_scale_rewards" in msg and "difficulty_scale_rewards" in msg, msg
        else:
            raise AssertionError("conflicting scale_rewards owners did not raise")
    print("PASS test_scale_rewards_single_owner_guard_raises")


def test_single_owner_alone_is_silent():
    """Either knob ALONE (or neither) validates clean — no raise, no warning (byte-identical
    default path)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tg._validate_loss_recipe(TrainConfig())
        tg._validate_loss_recipe(TrainConfig(grpo_scale_rewards=False))
        tg._validate_loss_recipe(TrainConfig(difficulty_scale_rewards=True))
    print("PASS test_single_owner_alone_is_silent")


def test_dr_grpo_std_removal_with_difficulty_advantage_warns():
    """Dr.GRPO's scale_rewards=False + difficulty_advantage both re-weight low-variance groups ->
    loud double-counting warning. grpo_scale_rewards=True (NOT the std-removal) must stay silent."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tg._validate_loss_recipe(TrainConfig(grpo_scale_rewards=False, difficulty_advantage=True))
    assert any("double-count" in str(w.message) for w in rec), [str(w.message) for w in rec]
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        tg._validate_loss_recipe(TrainConfig(grpo_scale_rewards=True, difficulty_advantage=True))
    assert not rec2, [str(w.message) for w in rec2]
    print("PASS test_dr_grpo_std_removal_with_difficulty_advantage_warns")


def test_gspo_passthrough_forwarded_and_dropped_on_old_trl():
    """The GSPO knob is a real passthrough: in the tuple, forwarded only when SET, and silently
    dropped by _supported on a GRPOConfig signature that predates importance_sampling_level (the
    pinned trl 0.12.2 has no GRPOConfig at all, so on this box it can never reach a trainer)."""
    assert ("grpo_importance_sampling_level", "importance_sampling_level") in _GRPO_PASSTHROUGH
    out = deepswe_grpo_kwargs(TrainConfig(grpo_importance_sampling_level="sequence",
                                          grpo_loss_type="grpo"))
    assert out == {"importance_sampling_level": "sequence", "loss_type": "grpo"}, out
    assert "importance_sampling_level" not in deepswe_grpo_kwargs(TrainConfig())

    def _old_grpo_config(loss_type=None, epsilon_high=None, scale_rewards=None):  # pre-0.20 shape
        pass

    kept = _supported(_old_grpo_config, out)
    assert kept == {"loss_type": "grpo"}, kept
    print("PASS test_gspo_passthrough_forwarded_and_dropped_on_old_trl")


def test_gspo_pairing_warning():
    """GSPO (sequence-level IS) + a per-token-summing loss_type -> warning (trl issue #3823);
    paired with 'grpo' (the required pairing) -> silent."""
    for bad in ("dr_grpo", "cispo", "dapo", "bnpo"):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            tg._validate_loss_recipe(TrainConfig(grpo_importance_sampling_level="sequence",
                                                 grpo_loss_type=bad))
        assert any("loss_type='grpo'" in str(w.message) for w in rec), (bad, [str(w.message) for w in rec])
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        tg._validate_loss_recipe(TrainConfig(grpo_importance_sampling_level="sequence",
                                             grpo_loss_type="grpo"))
    assert not rec2, [str(w.message) for w in rec2]
    print("PASS test_gspo_pairing_warning")


def test_greso_off_is_noop_and_imports_stay_pure():
    """cfg.greso False (the default) -> every task kept, no history, report {'enabled': False} —
    and, in a FRESH interpreter, the greso module is never even imported (and train_grpo's import
    graph stays torch/numpy-free)."""
    kept, skipped, report, hist = tg.greso_select(TrainConfig(), ["a", "b", "c"])
    assert kept == ["a", "b", "c"] and skipped == [] and hist is None
    assert report == {"enabled": False}, report
    code = (
        "import sys; sys.path.insert(0, {root!r}); "
        "from forgeloop.training import train_grpo as tg; "
        "from forgeloop.training.train_lora import TrainConfig; "
        "kept, sk, rep, h = tg.greso_select(TrainConfig(), ['t1', 't2']); "
        "assert kept == ['t1', 't2'] and rep == {{'enabled': False}} and h is None; "
        "assert 'forgeloop.training.greso' not in sys.modules, 'greso imported on the OFF path'; "
        "assert 'torch' not in sys.modules, 'train_grpo import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'train_grpo import pulled in numpy'"
    ).format(root=str(ROOT))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"greso OFF path is not pure:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_greso_off_is_noop_and_imports_stay_pure")


def test_greso_on_selects_deterministically_and_round_trips_state():
    """cfg.greso True: a long zero-variance streak is skipped under the seeded draw, a z==0 task is
    ALWAYS kept, an injected history is used as-is, and a persisted state file is loaded back."""
    from forgeloop.training import greso

    hist = greso.GresoHistory()
    for _ in range(50):
        hist.record("t-hard", [1.0, 1.0, 1.0, 1.0])   # degenerate 50 epochs -> z == 50
    hist.record("t-live", [0.0, 5.0, 12.0])           # informative -> z == 0
    assert hist.z("t-hard") == 50 and hist.z("t-live") == 0

    cfg = TrainConfig(greso=True, greso_pe=0.5, seed=0)
    kept, skipped, report, h2 = tg.greso_select(cfg, ["t-hard", "t-live"], history=hist)
    assert h2 is hist, "injected history must be used, not replaced"
    assert report["enabled"] is True and report["p_e"] == 0.5
    # p_skip(t-hard) = 1 - 0.5**50 ~ 1.0; random.Random(0)'s first draw (~0.844) < p_skip -> skipped.
    # t-live has z == 0 -> p_skip 0 -> ALWAYS kept.
    assert kept == ["t-live"] and skipped == ["t-hard"], (kept, skipped)

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "greso_state.json"
        sp.write_text(json.dumps(hist.to_dict()), encoding="utf-8")
        cfg2 = TrainConfig(greso=True, greso_pe=0.5, seed=0, greso_state_path=str(sp))
        kept2, skipped2, rep2, h3 = tg.greso_select(cfg2, ["t-hard", "t-live"])
        assert h3.z("t-hard") == 50, "state file not loaded"
        assert kept2 == ["t-live"] and skipped2 == ["t-hard"], (kept2, skipped2)
    print("PASS test_greso_on_selects_deterministically_and_round_trips_state")


def test_greso_select_fresh_draw_prevents_permanent_abandonment():
    """REGRESSION (Batch-10 review, HIGH): greso_select used the raw cfg.seed on EVERY run, so the
    uniform draw was one constant forever — once a task's p_skip crossed it (z=18, p_e=0.9 ->
    p_skip=0.8499 > random.Random(0).random()=0.8444) the task was skipped deterministically on
    every subsequent run, and a skipped run records nothing so z never moved: permanent
    abandonment, forbidden by the exploration floor. Fix: with seed=None the RNG is salted with
    the history's persistent draw counter, so consecutive runs draw INDEPENDENT uniforms and a
    high-z task is eventually kept."""
    from forgeloop.training import greso

    hist = greso.GresoHistory()
    for _ in range(18):
        hist.record("stuck", [0.0, 0.0, 0.0])
    assert hist.z("stuck") == 18

    cfg = TrainConfig(greso=True, greso_pe=0.9, seed=0)
    n_runs = 200
    kept_runs = 0
    skipped_runs = 0
    for _ in range(n_runs):  # simulate consecutive train_grpo runs sharing the persisted history
        kept, skipped, report, _h = tg.greso_select(cfg, ["stuck"], history=hist)
        assert report["enabled"] is True
        if kept:
            kept_runs += 1
        else:
            skipped_runs += 1
    # keep probability is p_e**z ~= 0.15 per run: both outcomes MUST occur across 200 fresh draws.
    assert kept_runs > 0, "high-z task was NEVER kept across 200 runs — permanent abandonment"
    assert skipped_runs > 0, "high-z task was never skipped — p_skip not applied?"
    # The draw counter advanced once per run (this is the run-varying salt, persisted via to_dict).
    assert hist.n_draws == n_runs, hist.n_draws
    assert "n_draws" in hist.to_dict(), "draw counter must persist with the state"

    # An EXPLICIT seed stays fully deterministic (the test/debug contract) and does not bump.
    before = hist.n_draws
    a = tg.greso_select(cfg, ["stuck"], history=hist, seed=42)[:3]
    b = tg.greso_select(cfg, ["stuck"], history=hist, seed=42)[:3]
    assert a == b and hist.n_draws == before
    print("PASS test_greso_select_fresh_draw_prevents_permanent_abandonment")


def test_greso_state_load_tolerates_corruption_and_persist_is_atomic():
    """REGRESSION (Batch-10 review): a run killed mid-write used to leave truncated JSON that made
    every later greso-enabled run crash at startup. Now: greso_select falls back to a FRESH history
    with a warning on a corrupt state file, and _greso_persist writes atomically (tmp+os.replace,
    no .tmp litter)."""
    from forgeloop.training import greso

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "greso_state.json"
        sp.write_text('{"z": {"stuck": 1', encoding="utf-8")  # truncated mid-write
        cfg = TrainConfig(greso=True, greso_pe=0.9, seed=0, greso_state_path=str(sp))
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            kept, skipped, report, hist = tg.greso_select(cfg, ["stuck"])
        assert kept == ["stuck"] and skipped == [], "fresh history -> z=0 -> always kept"
        assert hist is not None and hist.z("stuck") == 0
        assert any("unreadable" in str(w.message) for w in rec), [str(w.message) for w in rec]

        # _greso_persist: atomic write, correct payload, no tmp file left behind.
        hist.record_epoch("stuck", True)
        logs: list = []
        tg._greso_persist(cfg, hist, log=logs.append)
        assert any("persisted" in m for m in logs), logs
        restored = greso.GresoHistory.from_dict(json.loads(sp.read_text(encoding="utf-8")))
        assert restored.z("stuck") == 1 and restored.n_draws == hist.n_draws
        assert not list(Path(td).glob("*.tmp")), "atomic persist must not leave tmp litter"

        # No state path configured -> silent no-op, never raises.
        tg._greso_persist(TrainConfig(greso=True), hist, log=logs.append)
    print("PASS test_greso_state_load_tolerates_corruption_and_persist_is_atomic")


def test_cli_grpo_reports_greso_skip_honestly():
    """REGRESSION (Batch-10 review): a GRESO pre-rollout skip trains and saves NOTHING — the CLI
    must report {'trained': false, 'skipped': 'greso'} (not trained:true with an out_dir pointing
    at a missing/stale adapter)."""
    from forgeloop import cli

    real = tg.train_grpo
    tg.train_grpo = lambda cfg, task_file, smoke=False, log=print: None  # the skip-path contract
    try:
        args = cli.build_parser().parse_args(["train", "--grpo", "--rl-task", str(TASK)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli._cmd_train(args)
        assert rc == 0, buf.getvalue()
        out = json.loads(buf.getvalue())
        assert out["trained"] is False and out["skipped"] == "greso", out
        assert "out_dir" not in out, "a skipped run must not advertise an adapter dir"
    finally:
        tg.train_grpo = real
    print("PASS test_cli_grpo_reports_greso_skip_honestly")


def test_icepop_and_greso_flags_in_dry_run_plan_and_icepop_inert():
    """grpo_dry_run reports the Batch-10 gates (all OFF -> plan unchanged shape, flags False/{});
    with icepop ON the knobs appear under their passthrough names AND are dropped by _supported on
    any GRPOConfig signature that predates them (inert by construction)."""
    plan_off = tg.grpo_dry_run(TrainConfig(), TASK)
    assert plan_off["greso"] is False and plan_off["icepop"] is False
    assert plan_off["icepop_grpo_kwargs"] == {}, plan_off["icepop_grpo_kwargs"]

    plan_on = tg.grpo_dry_run(TrainConfig(icepop=True, greso=True, greso_pe=0.8), TASK)
    assert plan_on["greso"] is True and plan_on["greso_pe"] == 0.8
    assert plan_on["icepop"] is True
    assert plan_on["icepop_grpo_kwargs"] == {"icepop_beta": 2.0}, plan_on["icepop_grpo_kwargs"]

    plan_band = tg.grpo_dry_run(TrainConfig(icepop=True, icepop_lo=0.5, icepop_hi=5.0), TASK)
    assert plan_band["icepop_grpo_kwargs"] == {"icepop_beta": 2.0, "icepop_lo": 0.5,
                                               "icepop_hi": 5.0}, plan_band["icepop_grpo_kwargs"]

    def _grpo_config_sig(loss_type=None, scale_rewards=None, epsilon_high=None, beta=None):
        pass

    assert _supported(_grpo_config_sig, plan_band["icepop_grpo_kwargs"]) == {}, \
        "icepop_* knobs must be dropped by _supported (inert today)"
    print("PASS test_icepop_and_greso_flags_in_dry_run_plan_and_icepop_inert")


def test_full_config_loss_recipe_is_dr_grpo_and_self_consistent():
    """The shipped 24 GB full recipe turns Dr.GRPO ON (both knobs), leaves GSPO/CISPO/GRESO/IcePop
    off, owns scale_rewards exactly once, and passes its own validation with no warning."""
    cfg = TrainConfig.from_yaml(FULL_CFG)
    assert cfg.grpo_loss_type == "dr_grpo", cfg.grpo_loss_type
    assert cfg.grpo_scale_rewards is False, cfg.grpo_scale_rewards
    assert cfg.difficulty_scale_rewards is None, "scale_rewards must have a single owner"
    assert cfg.grpo_importance_sampling_level is None  # GSPO block stays commented out
    assert cfg.greso is False and cfg.icepop is False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tg._validate_loss_recipe(cfg)
    out = deepswe_grpo_kwargs(cfg)
    assert out["loss_type"] == "dr_grpo" and out["scale_rewards"] is False, out
    print("PASS test_full_config_loss_recipe_is_dr_grpo_and_self_consistent")


def test_cli_train_distill_is_dry_run_by_default():
    """`forgeloop train --distill` without --execute prints the distill dry-run plan (no torch);
    --execute exists and defaults False."""
    from forgeloop import cli

    with tempfile.TemporaryDirectory() as td:
        traj = Path(td) / "distill_trajectories.jsonl"
        traj.write_text(json.dumps({"prompt": "p", "completion": "c", "task_id": "t"}) + "\n",
                        encoding="utf-8")
        cfg_yaml = Path(td) / "cfg.yaml"
        cfg_yaml.write_text("distill:\n  trajectories_file: " + json.dumps(str(traj)) + "\n",
                            encoding="utf-8")
        args = cli.build_parser().parse_args(["train", "--distill", "--config", str(cfg_yaml)])
        assert args.distill is True and args.execute is False
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli._cmd_train(args)
        assert rc == 0, buf.getvalue()
        plan = json.loads(buf.getvalue())
        assert plan["mode"] == "distill-dry-run" and plan["n_trajectories"] == 1, plan
        assert "reverse KL" in plan["loss"]
    print("PASS test_cli_train_distill_is_dry_run_by_default")


def main() -> int:
    test_scale_rewards_single_owner_guard_raises()
    test_single_owner_alone_is_silent()
    test_dr_grpo_std_removal_with_difficulty_advantage_warns()
    test_gspo_passthrough_forwarded_and_dropped_on_old_trl()
    test_gspo_pairing_warning()
    test_greso_off_is_noop_and_imports_stay_pure()
    test_greso_on_selects_deterministically_and_round_trips_state()
    test_greso_select_fresh_draw_prevents_permanent_abandonment()
    test_greso_state_load_tolerates_corruption_and_persist_is_atomic()
    test_cli_grpo_reports_greso_skip_honestly()
    test_icepop_and_greso_flags_in_dry_run_plan_and_icepop_inert()
    test_full_config_loss_recipe_is_dr_grpo_and_self_consistent()
    test_cli_train_distill_is_dry_run_by_default()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
