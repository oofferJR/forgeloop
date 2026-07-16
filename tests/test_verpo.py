"""Batch-11: VeRPO density-calibrated dense weights (forgeloop/training/verpo.py) + reward wiring."""
from __future__ import annotations

import math

import pytest

from forgeloop.training import reward_dense, verpo
from forgeloop.training.reward import RewardWeights, _validate_shaping_anchor


# ---------------------------------------------------------------------------------------------
# density_estimate
# ---------------------------------------------------------------------------------------------

def test_density_empty_sample_is_zero():
    assert verpo.density_estimate(0.5, []) == 0.0


def test_density_higher_in_crowded_neighborhood():
    # Nine checks clustered at rho=0.9, one lone frontier check at rho=0.05.
    rhos = [0.9] * 9 + [0.05]
    dense_at_crowd = verpo.density_estimate(0.9, rhos)
    dense_at_frontier = verpo.density_estimate(0.05, rhos)
    assert dense_at_crowd > dense_at_frontier > 0.0


def test_density_invalid_bandwidth_raises():
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            verpo.density_estimate(0.5, [0.5], bandwidth=bad)


def test_density_clamps_out_of_range_rhos():
    # Out-of-range inputs are clamped, mirroring difficulty_weights — never raise, never extrapolate.
    d = verpo.density_estimate(2.0, [-1.0, 0.5, 7.0])
    assert math.isfinite(d) and d > 0.0


# ---------------------------------------------------------------------------------------------
# calibrated_weights — the cardinality-bias fix
# ---------------------------------------------------------------------------------------------

def test_empty_input_yields_empty():
    assert verpo.calibrated_weights({}) == {}


def test_normalized_weights_sum_to_one():
    w = verpo.calibrated_weights({"a": 0.9, "b": 0.9, "c": 0.1})
    assert math.isclose(math.fsum(w.values()), 1.0, rel_tol=1e-9)


def test_uniform_rhos_match_difficulty_weights():
    # With every check at the SAME pass-rate the KDE is a constant factor, so after L1
    # normalization the calibrated weights equal the plain difficulty weights exactly.
    rates = {"a": 0.5, "b": 0.5, "c": 0.5}
    cal = verpo.calibrated_weights(rates, alpha=2.0)
    plain = reward_dense.difficulty_weights(rates, alpha=2.0)
    for cmd in rates:
        assert math.isclose(cal[cmd], plain[cmd], rel_tol=1e-9)


def test_calibration_boosts_the_lone_frontier_check():
    # THE VeRPO claim: a crowd of easy checks must not out-mass one frontier check. Compare the
    # frontier check's SHARE under plain difficulty weighting vs density calibration.
    rates = {f"easy{i}": 0.9 for i in range(10)}
    rates["frontier"] = 0.05
    plain = reward_dense.difficulty_weights(rates, alpha=2.0)
    cal = verpo.calibrated_weights(rates, alpha=2.0)
    assert cal["frontier"] > plain["frontier"]
    # And the easy CROWD's collective mass shrinks correspondingly (weights are L1-normalized).
    crowd_plain = math.fsum(v for k, v in plain.items() if k != "frontier")
    crowd_cal = math.fsum(v for k, v in cal.items() if k != "frontier")
    assert crowd_cal < crowd_plain


def test_frontier_check_still_outweighs_any_single_easy_check():
    rates = {f"easy{i}": 0.95 for i in range(8)}
    rates["frontier"] = 0.0
    cal = verpo.calibrated_weights(rates, alpha=2.0)
    assert all(cal["frontier"] > cal[f"easy{i}"] for i in range(8))


def test_none_and_out_of_range_rhos_are_clamped():
    w = verpo.calibrated_weights({"a": None, "b": -0.5, "c": 1.5})
    assert set(w) == {"a", "b", "c"}
    assert all(math.isfinite(v) and v > 0.0 for v in w.values())
    # a and b both clamp to rho=0, so they weigh the same; c clamps to rho=1, strictly less.
    assert math.isclose(w["a"], w["b"], rel_tol=1e-9)
    assert w["c"] < w["a"]


def test_nonpositive_delta_falls_back_to_default():
    rates = {"a": 0.9, "b": 0.1}
    for bad in (0.0, -1.0, float("nan")):
        w = verpo.calibrated_weights(rates, delta=bad)
        ref = verpo.calibrated_weights(rates, delta=verpo.DELTA_DEFAULT)
        assert w == ref


def test_unnormalized_weights_are_raw_ratios():
    rates = {"a": 0.0}
    w = verpo.calibrated_weights(rates, alpha=2.0, normalize=False)
    dens = verpo.density_estimate(0.0, [0.0])
    assert math.isclose(w["a"], 1.0 / (dens + verpo.DELTA_DEFAULT), rel_tol=1e-9)


def test_feeds_dense_partial_credit_contract():
    # The output plugs straight into reward_dense.dense_partial_credit: all-pass -> 1.0, none -> 0.0.
    rates = {"a": 0.9, "b": 0.1}
    w = verpo.calibrated_weights(rates)
    assert reward_dense.dense_partial_credit([("a", True), ("b", True)], w) == pytest.approx(1.0)
    assert reward_dense.dense_partial_credit([("a", False), ("b", False)], w) == 0.0
    # Passing ONLY the frontier check earns more than passing ONLY the easy check.
    hard_only = reward_dense.dense_partial_credit([("a", False), ("b", True)], w)
    easy_only = reward_dense.dense_partial_credit([("a", True), ("b", False)], w)
    assert hard_only > easy_only


# ---------------------------------------------------------------------------------------------
# resolve_weights — the one dispatch switch reward.py consults
# ---------------------------------------------------------------------------------------------

def test_resolve_difficulty_is_byte_identical_to_batch2():
    rates = {"a": 0.9, "b": 0.2, "c": 0.5}
    assert (verpo.resolve_weights(rates, "difficulty", alpha=2.0)
            == reward_dense.difficulty_weights(rates, 2.0))


def test_resolve_verpo_matches_calibrated_weights():
    rates = {"a": 0.9, "b": 0.2}
    assert (verpo.resolve_weights(rates, "verpo", alpha=2.0, bandwidth=0.2, delta=0.5)
            == verpo.calibrated_weights(rates, 2.0, bandwidth=0.2, delta=0.5))


def test_resolve_none_bandwidth_delta_use_module_defaults():
    rates = {"a": 0.7, "b": 0.1}
    assert (verpo.resolve_weights(rates, "verpo")
            == verpo.calibrated_weights(rates, bandwidth=verpo.BANDWIDTH_DEFAULT,
                                        delta=verpo.DELTA_DEFAULT))


def test_resolve_unknown_mode_raises():
    with pytest.raises(ValueError, match="dense_calibration"):
        verpo.resolve_weights({"a": 0.5}, "kde")


# ---------------------------------------------------------------------------------------------
# RewardWeights wiring — default byte-identical; bad mode fails fast even for all-pass patches
# ---------------------------------------------------------------------------------------------

def test_reward_weights_default_calibration_is_difficulty():
    w = RewardWeights()
    assert w.dense_calibration == "difficulty"
    _validate_shaping_anchor(w)  # defaults must validate silently


def test_validate_shaping_anchor_rejects_unknown_calibration_when_dense_on():
    w = RewardWeights(dense=True, dense_calibration="kde")
    with pytest.raises(ValueError, match="dense_calibration"):
        _validate_shaping_anchor(w)


def test_validate_shaping_anchor_ignores_calibration_when_dense_off():
    # dense OFF -> the mode is unreachable; validation must not reject a latent typo that cannot
    # affect behavior (mirrors how the joint-cap guard only sums ENABLED terms).
    _validate_shaping_anchor(RewardWeights(dense=False, dense_calibration="kde"))


def test_validate_shaping_anchor_accepts_verpo_mode():
    _validate_shaping_anchor(RewardWeights(dense=True, dense_calibration="verpo"))


def test_validate_calibration_is_the_single_owner():
    # Batch-11 review fix: the mode set + bandwidth rule live in ONE place all layers consult.
    verpo.validate_calibration("difficulty")
    verpo.validate_calibration("verpo", 0.1)
    with pytest.raises(ValueError, match="dense_calibration"):
        verpo.validate_calibration("kde")
    with pytest.raises(ValueError, match="verpo_bandwidth"):
        verpo.validate_calibration("verpo", 0.0)
    # bandwidth is a verpo-mode concern only; difficulty mode ignores it.
    verpo.validate_calibration("difficulty", 0.0)


def test_validate_shaping_anchor_rejects_zero_bandwidth_when_dense_verpo():
    w = RewardWeights(dense=True, dense_calibration="verpo", verpo_bandwidth=0.0)
    with pytest.raises(ValueError, match="verpo_bandwidth"):
        _validate_shaping_anchor(w)


def test_calibrated_weights_rejects_bad_bandwidth():
    with pytest.raises(ValueError):
        verpo.calibrated_weights({"a": 0.5}, bandwidth=0.0)
