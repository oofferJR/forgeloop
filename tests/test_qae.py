"""Batch-11: QAE quantile-baseline advantage (forgeloop/training/qae.py) + config wiring."""
from __future__ import annotations

import math

import pytest

from forgeloop.training import qae
from forgeloop.training.train_lora import TrainConfig


# ---------------------------------------------------------------------------------------------
# quantile_baseline — the one-line swap, type-1 inverse CDF
# ---------------------------------------------------------------------------------------------

def test_two_regime_gate_on_binary_rewards():
    # HARD group: success rate p=0.25 <= 1-K (K=0.75) -> baseline 0 (only the rare success is +).
    assert qae.quantile_baseline([0, 0, 0, 1], k=0.75) == 0.0
    # EASY group: p=0.75 > 1-K -> baseline 1 (only the remaining failure is -).
    assert qae.quantile_baseline([0, 1, 1, 1], k=0.75) == 1.0


def test_k_one_is_group_max_and_small_k_is_min():
    assert qae.quantile_baseline([3.0, 1.0, 2.0], k=1.0) == 3.0
    assert qae.quantile_baseline([3.0, 1.0, 2.0], k=0.01) == 1.0


def test_baseline_is_always_an_observed_value():
    vals = [0.3, 9.1, 4.4, 2.2]
    for k in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        assert qae.quantile_baseline(vals, k) in vals


def test_empty_group_and_bad_k_raise():
    with pytest.raises(ValueError):
        qae.quantile_baseline([], k=0.75)
    for bad in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError):
            qae.quantile_baseline([1.0], k=bad)


# ---------------------------------------------------------------------------------------------
# qae_advantages
# ---------------------------------------------------------------------------------------------

def test_hard_group_failures_get_exactly_zero():
    adv = qae.qae_advantages([0, 0, 0, 1], k=0.75)
    assert adv[0] == adv[1] == adv[2] == 0.0
    assert adv[3] > 0.0


def test_easy_group_successes_get_exactly_zero():
    adv = qae.qae_advantages([0, 1, 1, 1], k=0.75)
    assert adv[1] == adv[2] == adv[3] == 0.0
    assert adv[0] < 0.0


def test_mean_baseline_would_differ():
    # Contrast with GRPO's mean baseline: under the mean, EVERY member of [0,0,0,1] is nonzero.
    vals = [0.0, 0.0, 0.0, 1.0]
    mean = sum(vals) / len(vals)
    assert all(abs(v - mean) > 0 for v in vals)  # mean baseline sprays gradient everywhere
    adv = qae.qae_advantages(vals, k=0.75)
    assert sum(1 for a in adv if a != 0.0) == 1  # QAE concentrates it on the rare success


def test_scale_false_skips_std_division():
    adv = qae.qae_advantages([0.0, 2.0], k=1.0, scale=False)
    assert adv == [-2.0, 0.0]


def test_zero_spread_group_is_safe():
    adv = qae.qae_advantages([1.0, 1.0, 1.0], k=0.75)
    assert adv == [0.0, 0.0, 0.0]  # eps floor prevents 0/0; all members sit at the baseline


def test_does_not_mutate_input():
    vals = [0.0, 1.0]
    qae.qae_advantages(vals, k=0.75)
    assert vals == [0.0, 1.0]


# ---------------------------------------------------------------------------------------------
# qae_report — the CPU monitor
# ---------------------------------------------------------------------------------------------

def test_report_hard_regime_zeroes_the_failures():
    r = qae.qae_report([0, 0, 0, 1], k=0.75)
    assert r["regime"] == "hard"
    assert r["baseline"] == 0.0
    assert r["n_zeroed"] == 3          # the failures: nonzero under mean, zero under QAE
    assert r["n_sign_flips"] == 0
    assert r["zeroed_fraction"] == pytest.approx(0.75)


def test_report_easy_regime_zeroes_the_successes():
    r = qae.qae_report([0, 1, 1, 1], k=0.75)
    assert r["regime"] == "easy"
    assert r["baseline"] == 1.0
    assert r["n_zeroed"] == 3          # the routine successes


def test_report_flat_group_and_empty_group():
    assert qae.qae_report([2.0, 2.0], k=0.5)["regime"] == "flat"
    r = qae.qae_report([], k=0.5)
    assert r == {"n_members": 0, "n_zeroed": 0, "n_sign_flips": 0,
                 "zeroed_fraction": 0.0, "regime": "flat", "baseline": 0.0, "k": 0.5}


def test_report_counts_sign_flips():
    # Baseline above the mean but below some members: members between mean and baseline flip sign.
    vals = [0.0, 4.0, 5.0, 6.0]  # mean 3.75; k=0.5 -> idx=1 -> baseline 4.0
    r = qae.qae_report(vals, k=0.5)
    assert r["baseline"] == 4.0
    # 0.0: negative under both. 4.0: + under mean (4>3.75), 0 under QAE -> zeroed.
    # 5.0, 6.0: positive under both. So 1 zeroed, 0 flips.
    assert r["n_zeroed"] == 1 and r["n_sign_flips"] == 0
    vals2 = [0.0, 3.0, 10.0]  # mean ~4.33; k=0.67 -> baseline 3.0? idx=ceil(2.01)-1=2 -> 10.0
    r2 = qae.qae_report(vals2, k=0.99)
    assert r2["baseline"] == 10.0
    # 3.0 was negative under mean and stays negative; 0.0 same; 10.0 positive->zero. No flips.
    assert r2["n_sign_flips"] == 0
    # A genuine flip: baseline BELOW the mean makes a below-mean member positive.
    vals3 = [0.0, 1.0, 1.0, 9.0]  # mean 2.75; k=0.5 -> idx=1 -> baseline 1.0
    r3 = qae.qae_report(vals3, k=0.26)  # idx=ceil(1.04)-1=1 -> baseline 1.0? sorted [0,1,1,9]
    assert r3["baseline"] == 1.0
    # 0.0: - under both. 1.0 x2: - under mean (1<2.75), 0 under QAE -> zeroed. 9.0: + both.
    assert r3["n_zeroed"] == 2 and r3["n_sign_flips"] == 0


def test_report_bad_k_raises():
    with pytest.raises(ValueError):
        qae.qae_report([1.0], k=0.0)


# ---------------------------------------------------------------------------------------------
# passthrough + TrainConfig wiring
# ---------------------------------------------------------------------------------------------

def test_qae_grpo_kwargs_collects_only_set_knobs():
    cfg = TrainConfig(qae=True, qae_k=0.8)
    assert qae.qae_grpo_kwargs(cfg) == {"qae_k": 0.8}
    cfg2 = TrainConfig(qae=True, qae_k=None)
    assert qae.qae_grpo_kwargs(cfg2) == {}


def test_trainconfig_defaults_off():
    cfg = TrainConfig()
    assert cfg.qae is False
    assert cfg.qae_k == 0.75
    assert cfg.shaping_audit is False
    assert cfg.dense_calibration == "difficulty"


def test_validate_loss_recipe_warns_on_qae_plus_difficulty_advantage():
    from forgeloop.training.train_grpo import _validate_loss_recipe
    cfg = TrainConfig(qae=True, difficulty_advantage=True)
    with pytest.warns(UserWarning, match="QAE"):
        _validate_loss_recipe(cfg)


def test_validate_loss_recipe_silent_on_qae_alone():
    import warnings as _w
    from forgeloop.training.train_grpo import _validate_loss_recipe
    with _w.catch_warnings():
        _w.simplefilter("error")
        _validate_loss_recipe(TrainConfig(qae=True))


def test_validate_loss_recipe_rejects_bad_dense_calibration():
    from forgeloop.training.train_grpo import _validate_loss_recipe
    with pytest.raises(ValueError, match="dense_calibration"):
        _validate_loss_recipe(TrainConfig(dense_calibration="kde"))


def test_validate_loss_recipe_rejects_qae_k_zero_at_config_time():
    # Batch-11 review fix: qae_k=0.0 is a config bug that must fail in dry-run — not be silently
    # rewritten to the default by a falsy-or (while the passthrough forwarded the raw 0.0).
    from forgeloop.training.train_grpo import _validate_loss_recipe
    with pytest.raises(ValueError, match="qae"):
        _validate_loss_recipe(TrainConfig(qae=True, qae_k=0.0))
    # None stays legal: the report falls back to K_DEFAULT.
    _validate_loss_recipe(TrainConfig(qae=True, qae_k=None))
    # And the knob is only validated when the gate is on (a latent value can't affect behavior).
    _validate_loss_recipe(TrainConfig(qae=False, qae_k=0.0))


def test_validate_loss_recipe_rejects_zero_verpo_bandwidth_at_config_time():
    # Batch-11 review fix: a degenerate KDE bandwidth must fail in dry-run, not mid-training on
    # the first FAILING completion inside the dense block.
    from forgeloop.training.train_grpo import _validate_loss_recipe
    with pytest.raises(ValueError, match="verpo_bandwidth"):
        _validate_loss_recipe(TrainConfig(dense_calibration="verpo", verpo_bandwidth=0.0))
    _validate_loss_recipe(TrainConfig(dense_calibration="verpo", verpo_bandwidth=0.1))


def test_grpo_dry_run_reports_batch11_flags():
    from pathlib import Path

    from forgeloop.training.train_grpo import grpo_dry_run
    task_yaml = Path(__file__).resolve().parents[1] / "examples" / "tasks" / "python_empty_input.yaml"
    cfg = TrainConfig(qae=True, qae_k=0.8, shaping_audit=True, dense_calibration="verpo")
    plan = grpo_dry_run(cfg, task_yaml)
    assert plan["qae"] is True
    assert plan["qae_grpo_kwargs"] == {"qae_k": 0.8}
    assert plan["shaping_audit"] is True
    assert plan["dense_calibration"] == "verpo"
    # And the defaults leave the plan clean.
    plan_default = grpo_dry_run(TrainConfig(), task_yaml)
    assert plan_default["qae"] is False
    assert plan_default["qae_grpo_kwargs"] == {}
    assert plan_default["dense_calibration"] == "difficulty"
