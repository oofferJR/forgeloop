"""Batch-11: gradient-cancellation audit (forgeloop/training/cancel_audit.py, arXiv:2605.02944)."""
from __future__ import annotations

import pytest

from forgeloop.training import cancel_audit


# ---------------------------------------------------------------------------------------------
# is_crossed_pair
# ---------------------------------------------------------------------------------------------

def test_crossed_pair_detected():
    a = [("x", True), ("y", False)]
    b = [("x", False), ("y", True)]
    assert cancel_audit.is_crossed_pair(a, b)
    assert cancel_audit.is_crossed_pair(b, a)  # symmetric


def test_dominating_pair_is_not_crossed():
    # a passes a strict superset — consistent direction, no conflict.
    a = [("x", True), ("y", True)]
    b = [("x", True), ("y", False)]
    assert not cancel_audit.is_crossed_pair(a, b)
    assert not cancel_audit.is_crossed_pair(b, a)


def test_identical_and_disjoint_vectors_are_not_crossed():
    a = [("x", True), ("y", False)]
    assert not cancel_audit.is_crossed_pair(a, list(a))
    # No shared check names -> nothing to conflict on.
    assert not cancel_audit.is_crossed_pair([("x", True)], [("z", True)])


def test_unshared_checks_ignored_but_shared_still_cross():
    a = [("x", True), ("y", False), ("only_a", True)]
    b = [("x", False), ("y", True), ("only_b", False)]
    assert cancel_audit.is_crossed_pair(a, b)


def test_empty_vectors_not_crossed():
    assert not cancel_audit.is_crossed_pair([], [])
    assert not cancel_audit.is_crossed_pair([("x", True)], [])


# ---------------------------------------------------------------------------------------------
# cancellation_report
# ---------------------------------------------------------------------------------------------

def test_flat_pass_count_reward_flags_the_cancellation_signature():
    # THE 2605.02944 case: crossed pass patterns + equal pass-count reward -> suspect tie.
    per_checks = [
        [("x", True), ("y", False)],   # passes x only -> reward 2.0
        [("x", False), ("y", True)],   # passes y only -> reward 2.0 (flat per_check credit)
    ]
    r = cancel_audit.cancellation_report(per_checks, [2.0, 2.0])
    assert r["n_pairs"] == 1
    assert r["n_crossed"] == 1
    assert r["n_cancel_suspect"] == 1
    assert r["cancel_suspect_fraction"] == 1.0


def test_unequal_rewards_arbitrate_the_conflict():
    # Crossed patterns at DIFFERENT rewards: conflict exists but the reward already ranks it.
    per_checks = [
        [("x", True), ("y", False)],
        [("x", False), ("y", True)],
    ]
    r = cancel_audit.cancellation_report(per_checks, [2.0, 3.1])
    assert r["n_crossed"] == 1
    assert r["n_cancel_suspect"] == 0


def test_anchored_group_has_no_suspect_pairs():
    # An all-pass patch vs partial patches: the anchor keeps it strictly on top, and the partial
    # pair here is dominating (not crossed) — the default reward's healthy shape.
    per_checks = [
        [("x", True), ("y", True)],    # all-pass -> 14.0 (per_check 4 + all_pass 10)
        [("x", True), ("y", False)],   # -> 2.0
        [("x", False), ("y", False)],  # -> 0.0
    ]
    r = cancel_audit.cancellation_report(per_checks, [14.0, 2.0, 0.0])
    assert r["n_pairs"] == 3
    assert r["n_crossed"] == 0
    assert r["n_cancel_suspect"] == 0


def test_fractions_and_small_groups():
    assert cancel_audit.cancellation_report([], [])["n_pairs"] == 0
    assert cancel_audit.cancellation_report([], [])["cancel_suspect_fraction"] == 0.0
    one = cancel_audit.cancellation_report([[("x", True)]], [1.0])
    assert one["n_pairs"] == 0 and one["crossed_fraction"] == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        cancel_audit.cancellation_report([[("x", True)]], [1.0, 2.0])


def test_nonfinite_rewards_never_tie():
    per_checks = [
        [("x", True), ("y", False)],
        [("x", False), ("y", True)],
    ]
    r = cancel_audit.cancellation_report(per_checks, [float("nan"), float("nan")])
    assert r["n_crossed"] == 1
    assert r["n_cancel_suspect"] == 0


def test_tie_tolerance_is_configurable():
    per_checks = [
        [("x", True), ("y", False)],
        [("x", False), ("y", True)],
    ]
    close = [2.0, 2.0 + 1e-6]
    strict = cancel_audit.cancellation_report(per_checks, close)  # default tol 1e-9
    loose = cancel_audit.cancellation_report(per_checks, close, tie_tol=1e-3)
    assert strict["n_cancel_suspect"] == 0
    assert loose["n_cancel_suspect"] == 1
