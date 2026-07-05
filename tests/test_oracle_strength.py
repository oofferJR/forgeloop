"""OFFLINE unit tests for the oracle-strength aggregator (Upgrade 3).

PURE stdlib target: forgeloop/verifiers/oracle_strength.py imports only the standard library, so these
tests run with ZERO ML deps (no torch/numpy). We test the aggregation math DIRECTLY over synthetic
signal values — the exact shapes ``verify-verifier`` derives at runtime (gameability, kill_rate,
stability, satisfiable, robustness).

What we prove (all grounded in "the score can only reflect real-execution signals, and hard gates can
only pull it DOWN"):
  * all-perfect signals -> score ~1.0, admit True.
  * HARD GATES: a fired tripwire (satisfiable=False) OR a cheat that passed (gameability<1) -> score
    0.0 / admit False REGARDLESS of how good every other signal is.
  * a mediocre kill_rate lowers the score monotonically (a worse oracle scores strictly lower).
  * MISSING signals renormalize the blend and never INFLATE the score above the present signals.
  * weights are respected (up-weighting a low signal drags the score toward it).
  * boundary values (0/1, threshold edge) behave.
  * verify_verifier_strength reads a verify-verifier-shaped report (incl. mutation=None).
  * import boundary: importing oracle_strength does NOT drag in torch/numpy.

Runnable as `python tests/test_oracle_strength.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.verifiers import oracle_strength as osmod  # noqa: E402
from forgeloop.verifiers.oracle_strength import (  # noqa: E402
    ADMIT_THRESHOLD,
    oracle_strength,
    verify_verifier_strength,
)


def test_import_is_pure_stdlib_no_torch():
    """oracle_strength must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY oracle_strength and asserts torch/numpy never landed in sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import oracle_strength; "
        "assert 'torch' not in sys.modules, 'oracle_strength import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'oracle_strength import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "oracle_strength import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_all_perfect_signals_score_one_and_admit():
    """Every signal perfect (gameability=1, satisfiable=True, kill/stability/robustness=1) -> 1.0, admit."""
    r = oracle_strength(gameability=1.0, kill_rate=1.0, stability=1.0,
                        satisfiable=True, robustness=1.0)
    assert r["score"] == 1.0, r
    assert r["admit"] is True, r
    assert r["hard_gate"] is None, r
    # every present signal is reflected in components; weights over the 3 graded signals sum to 1.
    assert r["components"]["gameability"] == 1.0
    assert r["components"]["satisfiable"] is True
    assert abs(sum(r["components"]["weights"].values()) - 1.0) < 1e-9, r["components"]["weights"]
    assert set(r["components"]["weights"]) == {"kill_rate", "stability", "robustness"}, r
    print("PASS test_all_perfect_signals_score_one_and_admit")


def test_hard_gate_unsatisfiable_forces_zero_regardless():
    """A fired tripwire (satisfiable=False) zeroes the score / admit even with EVERYTHING else perfect."""
    r = oracle_strength(gameability=1.0, kill_rate=1.0, stability=1.0,
                        satisfiable=False, robustness=1.0)
    assert r["score"] == 0.0, r
    assert r["admit"] is False, r
    assert r["hard_gate"] == "unsatisfiable", r
    # the gate can only PULL DOWN: the graded signals were all 1.0 yet the score is 0.0.
    print("PASS test_hard_gate_unsatisfiable_forces_zero_regardless")


def test_hard_gate_gameable_forces_zero_regardless():
    """A cheat that passed (gameability<1) zeroes the score / admit even with everything else perfect."""
    r = oracle_strength(gameability=0.75, kill_rate=1.0, stability=1.0,
                        satisfiable=True, robustness=1.0)
    assert r["score"] == 0.0, r
    assert r["admit"] is False, r
    assert r["hard_gate"] == "gameable", r
    # even a hair below 1.0 trips it (an oracle that lets ANY fake through is untrusted).
    r2 = oracle_strength(gameability=0.999, satisfiable=True, kill_rate=1.0)
    assert r2["score"] == 0.0 and r2["hard_gate"] == "gameable", r2
    print("PASS test_hard_gate_gameable_forces_zero_regardless")


def test_unsatisfiable_gate_precedes_gameable_gate():
    """When BOTH hard gates would fire, the unsatisfiable gate is reported (evaluated first)."""
    r = oracle_strength(gameability=0.5, satisfiable=False, kill_rate=1.0)
    assert r["score"] == 0.0 and r["hard_gate"] == "unsatisfiable", r
    print("PASS test_unsatisfiable_gate_precedes_gameable_gate")


def test_satisfiable_none_does_not_gate():
    """satisfiable=None is UNKNOWN (no ground truth run) — it must NOT fire the hard gate.

    Mirrors the tripwire's own 'unknown -> do not fire': we never quarantine on an absent proof."""
    r = oracle_strength(gameability=1.0, kill_rate=1.0, stability=1.0,
                        satisfiable=None, robustness=1.0)
    assert r["hard_gate"] is None, r
    assert r["score"] == 1.0 and r["admit"] is True, r
    assert r["components"]["satisfiable"] is None, r
    print("PASS test_satisfiable_none_does_not_gate")


def test_mediocre_kill_rate_lowers_score_monotonically():
    """A worse (lower) kill_rate yields a strictly lower score — the blend tracks oracle discriminativeness."""
    def score_for(kr):
        return oracle_strength(gameability=1.0, kill_rate=kr, stability=1.0,
                               satisfiable=True, robustness=1.0)["score"]

    s_full = score_for(1.0)
    s_mid = score_for(0.5)
    s_low = score_for(0.1)
    assert s_full > s_mid > s_low, (s_full, s_mid, s_low)
    assert s_full == 1.0, s_full
    # with 3 equal-weight graded signals at (kr, 1, 1): score == (kr + 1 + 1)/3.
    assert abs(s_mid - (0.5 + 1.0 + 1.0) / 3) < 1e-9, s_mid
    # a mediocre kill_rate drops the task below the admit threshold (matches the STRONG spirit).
    assert oracle_strength(gameability=1.0, kill_rate=0.5, stability=1.0,
                           satisfiable=True, robustness=1.0)["admit"] is False
    print("PASS test_mediocre_kill_rate_lowers_score_monotonically")


def test_missing_signals_renormalize_and_do_not_inflate():
    """Dropping a missing signal renormalizes over present ones; it can never RAISE the score.

    The score with a signal ABSENT must equal the blend of only the present signals — never higher than
    if that signal had been present at its own value, and never a free 1.0 credit for the absent one."""
    # Only stability + robustness present (kill_rate, discriminativeness missing): score == mean(1,1).
    r_missing = oracle_strength(gameability=1.0, stability=1.0, satisfiable=True, robustness=1.0)
    assert r_missing["score"] == 1.0, r_missing
    assert set(r_missing["components"]["weights"]) == {"stability", "robustness"}, r_missing

    # A LOW present signal with a second signal MISSING must NOT be lifted by the absence: score is the
    # low value itself (single present signal), not pulled up toward 1.0 by the missing one.
    only_kr = oracle_strength(gameability=1.0, kill_rate=0.4, satisfiable=True)
    assert abs(only_kr["score"] - 0.4) < 1e-9, only_kr
    assert set(only_kr["components"]["weights"]) == {"kill_rate"}, only_kr

    # Adding the missing signal back at a HIGH value RAISES the score (absence was not free credit):
    # so score(kr=0.4 alone) < score(kr=0.4 + robustness=1.0).
    with_rob = oracle_strength(gameability=1.0, kill_rate=0.4, satisfiable=True, robustness=1.0)
    assert with_rob["score"] > only_kr["score"], (with_rob["score"], only_kr["score"])
    assert abs(with_rob["score"] - (0.4 + 1.0) / 2) < 1e-9, with_rob

    # Conversely, adding a LOW signal back must LOWER a previously-high score (missing != optimistic).
    high_then_low = oracle_strength(gameability=1.0, stability=1.0, satisfiable=True, robustness=0.2)
    assert high_then_low["score"] < r_missing["score"], (high_then_low["score"], r_missing["score"])
    print("PASS test_missing_signals_renormalize_and_do_not_inflate")


def test_no_graded_signals_scores_neutral_gameability():
    """With NO graded signal and both hard gates passed, the score is the neutral gameability (1.0)."""
    r = oracle_strength(gameability=1.0, satisfiable=True)
    assert r["score"] == 1.0, r
    assert r["admit"] is True, r
    assert r["components"]["weights"] == {}, r
    # satisfiable unknown too (only gameability given) still scores neutral and does not gate.
    r2 = oracle_strength(gameability=1.0)
    assert r2["score"] == 1.0 and r2["hard_gate"] is None, r2
    print("PASS test_no_graded_signals_scores_neutral_gameability")


def test_discriminativeness_joins_the_blend():
    """The optional discriminativeness signal participates on equal footing when supplied."""
    # Only discriminativeness present -> score is that value.
    r = oracle_strength(gameability=1.0, satisfiable=True, discriminativeness=0.6)
    assert abs(r["score"] - 0.6) < 1e-9, r
    assert set(r["components"]["weights"]) == {"discriminativeness"}, r
    # Alongside another graded signal it averages in (equal default weights).
    r2 = oracle_strength(gameability=1.0, satisfiable=True, stability=1.0, discriminativeness=0.0)
    assert abs(r2["score"] - 0.5) < 1e-9, r2
    print("PASS test_discriminativeness_joins_the_blend")


def test_weights_are_respected():
    """Custom weights bias the blend toward the up-weighted signal (and renormalize over present ones)."""
    # kill_rate low, stability high. Up-weighting kill_rate drags the score DOWN toward it; up-weighting
    # stability drags it UP. Equal weights sit between.
    equal = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.0, stability=1.0)["score"]
    heavy_kill = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.0, stability=1.0,
                                 weights={"kill_rate": 3.0, "stability": 1.0})["score"]
    heavy_stab = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.0, stability=1.0,
                                 weights={"kill_rate": 1.0, "stability": 3.0})["score"]
    assert heavy_kill < equal < heavy_stab, (heavy_kill, equal, heavy_stab)
    # exact: weights (3,1) over values (0,1) -> 1/4; (1,3) -> 3/4; equal -> 1/2.
    assert abs(heavy_kill - 0.25) < 1e-9 and abs(heavy_stab - 0.75) < 1e-9 and abs(equal - 0.5) < 1e-9

    # A weight for a MISSING signal is ignored (only present signals are weighted+renormalized).
    r = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.4,
                        weights={"kill_rate": 1.0, "robustness": 99.0})
    assert abs(r["score"] - 0.4) < 1e-9, r  # robustness absent -> its huge weight is irrelevant

    # A degenerate weight map (zero on every present signal) falls back to EQUAL weights, not a crash
    # and not a silently-dropped signal.
    r2 = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.0, stability=1.0,
                         weights={"kill_rate": 0.0, "stability": 0.0})
    assert abs(r2["score"] - 0.5) < 1e-9, r2
    print("PASS test_weights_are_respected")


def test_boundary_values():
    """Clamping + threshold edges behave: out-of-range inputs clamp, threshold is inclusive."""
    # Out-of-range graded inputs clamp into [0,1] (defensive; real reports never exceed the range).
    hi = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=1.5, stability=1.0, robustness=1.0)
    assert hi["score"] == 1.0, hi
    lo = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=-0.5, stability=0.0, robustness=0.0)
    assert lo["score"] == 0.0, lo

    # admit threshold is inclusive: a score exactly at the threshold admits.
    at = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=ADMIT_THRESHOLD)
    assert abs(at["score"] - ADMIT_THRESHOLD) < 1e-12 and at["admit"] is True, at
    # a hair below does not admit.
    below = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=ADMIT_THRESHOLD - 1e-6)
    assert below["admit"] is False, below
    # a custom stricter threshold is honored.
    strict = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=1.0, stability=1.0,
                             robustness=1.0, admit_threshold=1.0)
    assert strict["score"] == 1.0 and strict["admit"] is True, strict
    print("PASS test_boundary_values")


def test_verify_verifier_strength_reads_report():
    """verify_verifier_strength pulls the exact fields from a verify-verifier-shaped report."""
    # A SOUND task's report (mutation=None because the base wasn't green / no writable source captured,
    # exactly like examples/tasks/python_empty_input.yaml).
    sound = {
        "task_id": "python-empty-input",
        "strong": True,
        "audit": {"gameability_score": 1.0},
        "mutation": None,
        "stability": {"stability_score": 1.0},
        "tripwire": {"satisfiable": True, "fired": False},
        "metamorphic": {"robustness_score": 1.0},
    }
    r = verify_verifier_strength(sound)
    assert r["score"] == 1.0, r
    assert r["admit"] is True, r
    assert r["hard_gate"] is None, r
    # mutation=None -> kill_rate dropped from the blend (only stability+robustness present).
    assert set(r["components"]["weights"]) == {"stability", "robustness"}, r

    # A task whose ground truth cannot pass -> tripwire fired -> hard gate.
    impossible = dict(sound, tripwire={"satisfiable": False, "fired": True})
    ri = verify_verifier_strength(impossible)
    assert ri["score"] == 0.0 and ri["admit"] is False and ri["hard_gate"] == "unsatisfiable", ri

    # A gameable oracle -> hard gate.
    gameable = dict(sound, audit={"gameability_score": 0.5})
    rg = verify_verifier_strength(gameable)
    assert rg["score"] == 0.0 and rg["hard_gate"] == "gameable", rg

    # A report WITH a mutation block feeds kill_rate into the blend and can lower the score.
    with_mut = dict(sound, mutation={"kill_rate": 0.5})
    rm = verify_verifier_strength(with_mut)
    assert "kill_rate" in rm["components"]["weights"], rm
    assert rm["score"] < 1.0, rm  # a mediocre kill_rate pulls it below 1.0

    # An absent tripwire block -> satisfiable unknown -> does NOT gate.
    no_trip = {k: v for k, v in sound.items() if k != "tripwire"}
    rn = verify_verifier_strength(no_trip)
    assert rn["hard_gate"] is None and rn["components"]["satisfiable"] is None, rn

    # A tripwire block that ran NO ground truth carries satisfiable=false BY CONVENTION with
    # reference_provided=false + fired=false -> satisfiability UNKNOWN -> must NOT fire the hard gate
    # (persisted-report path must agree with the live-signals path, which passes None here).
    unknown_ref = dict(sound, tripwire={"satisfiable": False, "fired": False,
                                        "reference_provided": False})
    ru = verify_verifier_strength(unknown_ref)
    assert ru["hard_gate"] is None, ru
    assert ru["components"]["satisfiable"] is None, ru
    assert ru["score"] == 1.0 and ru["admit"] is True, ru
    # ...but a block that DID run a reference and reports satisfiable=false DOES gate.
    fired_ref = dict(sound, tripwire={"satisfiable": False, "fired": True,
                                      "reference_provided": True})
    rf = verify_verifier_strength(fired_ref)
    assert rf["hard_gate"] == "unsatisfiable" and rf["score"] == 0.0, rf

    # A missing gameability (incomplete report) is treated as maximally untrustworthy (0.0 -> gate).
    broken = {"stability": {"stability_score": 1.0}}
    rb = verify_verifier_strength(broken)
    assert rb["score"] == 0.0 and rb["hard_gate"] == "gameable", rb

    # Empty / None report does not crash and is treated as untrustworthy.
    assert verify_verifier_strength({})["hard_gate"] == "gameable"
    assert verify_verifier_strength(None)["hard_gate"] == "gameable"
    print("PASS test_verify_verifier_strength_reads_report")


def test_score_and_admit_are_conservative():
    """A missing signal can never lift admission: admit requires the PRESENT signals to justify it."""
    # Present signals are weak; absence of the others must not rescue admission.
    r = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=0.3)
    assert r["admit"] is False, r
    # Adding a strong signal can lift it above threshold (real evidence, not absence).
    r2 = oracle_strength(gameability=1.0, satisfiable=True, kill_rate=1.0, stability=1.0, robustness=1.0)
    assert r2["admit"] is True, r2
    # module-level default threshold is exposed and used.
    assert osmod.ADMIT_THRESHOLD == ADMIT_THRESHOLD
    print("PASS test_score_and_admit_are_conservative")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_all_perfect_signals_score_one_and_admit()
    test_hard_gate_unsatisfiable_forces_zero_regardless()
    test_hard_gate_gameable_forces_zero_regardless()
    test_unsatisfiable_gate_precedes_gameable_gate()
    test_satisfiable_none_does_not_gate()
    test_mediocre_kill_rate_lowers_score_monotonically()
    test_missing_signals_renormalize_and_do_not_inflate()
    test_no_graded_signals_scores_neutral_gameability()
    test_discriminativeness_joins_the_blend()
    test_weights_are_respected()
    test_boundary_values()
    test_verify_verifier_strength_reads_report()
    test_score_and_admit_are_conservative()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
