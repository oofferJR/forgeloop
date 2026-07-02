"""Offline unit tests for forgeloop/training/verifier_metrics.py — pure stdlib, NO torch.

These prove the calibration/ranking math directly (no models, no execution):
  * auc == 1.0 for a perfectly-ordered ranker, ~0.5 for an uninformative one, 0.0 anti-correlated,
    and handles ties + degenerate single-class input.
  * ece == 0 for perfectly-calibrated probabilities and > 0 for an over-confident ranker.
  * lcb lowers a high-but-uncertain score below a low-but-confident one, and beta=0 is a no-op.
  * kendall_tau is +1 for identical order, -1 for reversed.

Runnable as `python tests/test_verifier_metrics.py` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.verifier_metrics import auc, ece, kendall_tau, lcb  # noqa: E402


def test_auc_perfect_and_random():
    # perfectly ordered: every positive scores strictly above every negative
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    assert auc(labels, scores) == 1.0, auc(labels, scores)

    # perfectly anti-correlated: positives score below negatives
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0, auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])

    # uninformative: all identical scores -> every pair is a tie -> 0.5
    assert abs(auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9

    # interleaved (one positive below one negative) -> strictly between random and perfect
    a = auc([0, 1, 0, 1], [0.2, 0.4, 0.6, 0.8])
    assert 0.5 < a < 1.0, a
    print("PASS test_auc_perfect_and_random")


def test_auc_degenerate_single_class():
    # only one class present: no ranking to measure -> report 0.5 rather than raise/NaN
    assert auc([1, 1, 1], [0.3, 0.6, 0.9]) == 0.5
    assert auc([0, 0], [0.1, 0.2]) == 0.5
    assert auc([], []) == 0.5
    print("PASS test_auc_degenerate_single_class")


def test_ece_calibrated_vs_overconfident():
    # Perfectly calibrated: in the "0.0" bucket 0% pass, in the "1.0" bucket 100% pass.
    # conf==acc in every occupied bucket -> ECE == 0.
    labels = [0, 0, 1, 1]
    scores = [0.0, 0.0, 1.0, 1.0]
    assert ece(labels, scores, bins=10) == 0.0, ece(labels, scores, bins=10)

    # Over-confident: claims p~1.0 for everything but only half really pass -> large ECE.
    over_labels = [0, 0, 1, 1]
    over_scores = [0.99, 0.99, 0.99, 0.99]
    e = ece(over_labels, over_scores, bins=10)
    assert e > 0.4, e  # confidence 0.99 vs accuracy 0.5 => ~0.49

    # A well-calibrated 0.5-bucket: confidence 0.5, real pass-rate 0.5 -> ~0 error.
    mid = ece([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], bins=10)
    assert mid < 1e-9, mid

    # over-confident ECE strictly exceeds the calibrated one (the whole point of the gate)
    assert e > ece(labels, scores, bins=10)
    print(f"PASS test_ece_calibrated_vs_overconfident (calibrated=0.0, overconfident={e:.3f})")


def test_ece_empty_is_zero():
    assert ece([], [], bins=10) == 0.0
    print("PASS test_ece_empty_is_zero")


def test_lcb_penalizes_uncertainty():
    # A high score with high uncertainty must fall below a lower score with low uncertainty.
    high_uncertain = lcb(0.90, uncertainty=0.30, beta=1.0)   # 0.60
    low_confident = lcb(0.80, uncertainty=0.02, beta=1.0)    # 0.78
    assert low_confident > high_uncertain, (low_confident, high_uncertain)

    # beta == 0 is a no-op: LCB reduces to the raw score.
    assert lcb(0.9, uncertainty=0.5, beta=0.0) == 0.9

    # larger beta => more pessimistic (lower bound).
    assert lcb(0.9, 0.2, beta=2.0) < lcb(0.9, 0.2, beta=1.0)

    # negative/zero uncertainty can never RAISE the score above its raw value.
    assert lcb(0.5, uncertainty=-1.0, beta=1.0) == 0.5
    print("PASS test_lcb_penalizes_uncertainty")


def test_kendall_tau_order():
    assert kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    # one swapped pair out of 6 -> (5 - 1) / 6
    tau = kendall_tau([1, 2, 3, 4], [1, 2, 4, 3])
    assert abs(tau - (4 / 6)) < 1e-9, tau
    assert kendall_tau([1], [1]) == 0.0  # < 2 elements
    print("PASS test_kendall_tau_order")


def main() -> int:
    test_auc_perfect_and_random()
    test_auc_degenerate_single_class()
    test_ece_calibrated_vs_overconfident()
    test_ece_empty_is_zero()
    test_lcb_penalizes_uncertainty()
    test_kendall_tau_order()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
