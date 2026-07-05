"""OFFLINE unit tests for the per-check discriminativeness breakdown (Upgrade 2).

PURE stdlib target: forgeloop/verifiers/check_strength.py runs PURE SET MATH over synthetic
killed-mutant records — the exact shape the audit integration attaches to each MutantResult as its
ADDITIVE ``failing_checks`` field (the non-setup check commands that FAILED on that mutant). ZERO ML
deps (no torch/numpy), no network, no sandbox.

What we prove (all grounded in executed kill outcomes — never a model):
  * a check that is the SOLE failing check on some killed mutant is NON-redundant (unique_kills > 0).
  * a check that only ever CO-FIRES with another check is redundant (unique_kills == 0) but not weak.
  * a check that fires on NOTHING is weak (total_kills == 0) — surfaced only when the full check
    universe is supplied (the kill matrix alone can't show a check that left no trace).
  * discriminativeness == fraction of NON-redundant checks, computed correctly.
  * survived mutants (no failing checks) carry no signal and are ignored.
  * empty input -> all-zero report, NO division by zero.
  * killed mutant with an EMPTY failing set counts toward n_killed but attributes no kill.
  * dict/attribute/MutantResult record shapes are all accepted.
  * import boundary: importing check_strength does NOT drag in torch/numpy.

Runnable as ``python tests/test_check_strength.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.verifiers import check_strength  # noqa: E402
from forgeloop.verifiers.check_strength import (  # noqa: E402
    per_check_discriminativeness,
    per_check_discriminativeness_with_universe,
    summarize,
    to_dict,
)


# A minimal stand-in for the shape audit.MutantResult will carry after the integration adds the
# ADDITIVE ``failing_checks`` field. Tests exercise this AND plain dicts AND ad-hoc attr objects so
# the extractor is proven duck-typed against every record shape the CLI might hand it.
@dataclass
class _Rec:
    killed: bool = True
    failing_checks: list = field(default_factory=list)


def test_sole_killer_is_non_redundant():
    """A check that alone kills a mutant is NON-redundant (unique_kills > 0, not weak)."""
    records = [
        _Rec(killed=True, failing_checks=["A"]),            # A is the sole killer here
        _Rec(killed=True, failing_checks=["A", "B"]),        # A and B co-fire
    ]
    rep = per_check_discriminativeness(records)
    a = rep.checks["A"]
    assert a.total_kills == 2, a.total_kills
    assert a.unique_kills == 1, a.unique_kills
    assert a.redundant is False, "A is the sole killer of a mutant -> not redundant"
    assert a.weak is False, "A caught mutants -> not weak"
    assert rep.n_killed == 2, rep.n_killed
    print("PASS test_sole_killer_is_non_redundant")


def test_co_fire_only_check_is_redundant_not_weak():
    """A check that ONLY ever co-fires with another is redundant (unique_kills 0) but not weak."""
    records = [
        _Rec(killed=True, failing_checks=["A", "B"]),   # B never fires alone...
        _Rec(killed=True, failing_checks=["A", "B"]),   # ...always alongside A
        _Rec(killed=True, failing_checks=["A"]),        # A does fire alone -> A non-redundant
    ]
    rep = per_check_discriminativeness(records)
    b = rep.checks["B"]
    assert b.total_kills == 2, b.total_kills
    assert b.unique_kills == 0, "B was never the SOLE failing check"
    assert b.redundant is True, "B only ever co-fires -> redundant"
    assert b.weak is False, "B did catch mutants (just never alone) -> not weak"

    a = rep.checks["A"]
    assert a.redundant is False, "A killed the 3rd mutant alone -> non-redundant"

    # discriminativeness: 1 of 2 checks (A) is non-redundant -> 0.5.
    assert rep.n_redundant == 1 and "B" in rep.redundant_checks, rep.to_dict()
    assert abs(rep.discriminativeness - 0.5) < 1e-12, rep.discriminativeness
    print("PASS test_co_fire_only_check_is_redundant_not_weak")


def test_check_that_fires_on_nothing_is_weak():
    """A check present in the universe but firing on NO mutant is weak (and redundant)."""
    records = [
        _Rec(killed=True, failing_checks=["A"]),
        _Rec(killed=True, failing_checks=["A", "B"]),
    ]
    # C is a real check command but it never appears in any failing set -> caught nothing.
    rep = per_check_discriminativeness_with_universe(records, all_check_commands=["A", "B", "C"])
    c = rep.checks["C"]
    assert c.total_kills == 0, c.total_kills
    assert c.weak is True, "C fired on nothing -> weak"
    assert c.redundant is True, "a weak check is trivially redundant too"
    assert "C" in rep.weak_checks and rep.n_weak == 1, rep.to_dict()

    # Without the universe, C is invisible (the kill matrix leaves no trace of a never-firing check).
    rep_no_universe = per_check_discriminativeness(records)
    assert "C" not in rep_no_universe.checks, "C cannot be inferred from the kill matrix alone"
    assert rep_no_universe.n_weak == 0, rep_no_universe.n_weak
    print("PASS test_check_that_fires_on_nothing_is_weak")


def test_discriminativeness_fraction_is_correct():
    """discriminativeness == (# non-redundant checks) / (# checks), exactly."""
    # A: sole killer (non-redundant). B: only co-fires (redundant). C: fires on nothing (weak/redundant).
    records = [
        _Rec(killed=True, failing_checks=["A"]),
        _Rec(killed=True, failing_checks=["A", "B"]),
        _Rec(killed=True, failing_checks=["B", "A"]),  # order-insensitive: still co-fire for B
    ]
    rep = per_check_discriminativeness_with_universe(records, all_check_commands=["A", "B", "C"])
    # Only A is non-redundant among {A,B,C} -> 1/3.
    assert rep.n_checks == 3, rep.n_checks
    assert rep.n_redundant == 2, rep.redundant_checks
    assert abs(rep.discriminativeness - 1 / 3) < 1e-12, rep.discriminativeness
    # redundant/weak name lists are sorted & correct.
    assert rep.redundant_checks == ["B", "C"], rep.redundant_checks
    assert rep.weak_checks == ["C"], rep.weak_checks
    print("PASS test_discriminativeness_fraction_is_correct")


def test_survived_mutants_carry_no_signal():
    """A survived mutant (killed False, no failing checks) is ignored — killed nothing."""
    records = [
        _Rec(killed=True, failing_checks=["A"]),
        _Rec(killed=False, failing_checks=[]),        # survivor: no signal
        _Rec(killed=False, failing_checks=[]),        # survivor: no signal
    ]
    rep = per_check_discriminativeness(records)
    assert rep.n_killed == 1, "only the one killed mutant counts"
    assert rep.checks["A"].total_kills == 1, rep.checks["A"].total_kills
    assert rep.checks["A"].unique_kills == 1
    assert rep.discriminativeness == 1.0, "the sole observed check is non-redundant"
    print("PASS test_survived_mutants_carry_no_signal")


def test_killed_mutant_with_empty_failing_set_counts_but_attributes_nothing():
    """A killed mutant with an EMPTY failing set (e.g. path-violation kill) counts in n_killed only."""
    records = [
        _Rec(killed=True, failing_checks=[]),        # killed, but no failing check recorded
        _Rec(killed=True, failing_checks=["A"]),
    ]
    rep = per_check_discriminativeness(records)
    assert rep.n_killed == 2, "both killed mutants counted in the denominator"
    assert rep.checks["A"].total_kills == 1, "only the recorded failing check gets the credit"
    assert rep.n_checks == 1, "the empty-failing-set mutant introduced no check"
    print("PASS test_killed_mutant_with_empty_failing_set_counts_but_attributes_nothing")


def test_empty_input_is_all_zero_no_div_by_zero():
    """Empty records -> a zeroed report with NO division by zero."""
    rep = per_check_discriminativeness([])
    assert rep.n_checks == 0 and rep.n_killed == 0
    assert rep.n_redundant == 0 and rep.n_weak == 0
    assert rep.discriminativeness == 0.0, rep.discriminativeness
    assert rep.checks == {} and rep.redundant_checks == [] and rep.weak_checks == []
    # empty universe path is equally safe.
    rep2 = per_check_discriminativeness_with_universe([], all_check_commands=[])
    assert rep2.discriminativeness == 0.0 and rep2.n_checks == 0
    # a universe with checks but ZERO killed mutants -> every check weak, no div-by-zero.
    rep3 = per_check_discriminativeness_with_universe([], all_check_commands=["A", "B"])
    assert rep3.n_killed == 0 and rep3.n_checks == 2
    assert rep3.n_weak == 2 and rep3.discriminativeness == 0.0, rep3.to_dict()
    print("PASS test_empty_input_is_all_zero_no_div_by_zero")


def test_accepts_dict_and_attr_record_shapes():
    """The extractor is duck-typed: plain dicts and bare attr objects work like MutantResult."""
    class _Bare:
        def __init__(self, killed, failing):
            self.killed = killed
            self.failing_checks = failing

    dict_records = [
        {"killed": True, "failing_checks": ["A"]},
        {"killed": True, "failing_checks": ["A", "B"]},
    ]
    rep_d = per_check_discriminativeness(dict_records)
    assert rep_d.checks["A"].unique_kills == 1 and rep_d.checks["B"].redundant is True

    attr_records = [_Bare(True, ["A"]), _Bare(True, ["A", "B"])]
    rep_a = per_check_discriminativeness(attr_records)
    assert rep_a.checks["A"].unique_kills == 1 and rep_a.checks["B"].redundant is True

    # A dict WITHOUT an explicit killed flag but with a failing set is treated as killed.
    rep_infer = per_check_discriminativeness([{"failing_checks": ["A"]}])
    assert rep_infer.n_killed == 1 and rep_infer.checks["A"].unique_kills == 1

    # Duplicate failing command within one mutant is de-duplicated (counts once for that mutant).
    rep_dup = per_check_discriminativeness([_Rec(killed=True, failing_checks=["A", "A"])])
    assert rep_dup.checks["A"].total_kills == 1, "a repeated command counts once per mutant"
    assert rep_dup.checks["A"].unique_kills == 1, "de-duped to a single failing check -> sole killer"
    print("PASS test_accepts_dict_and_attr_record_shapes")


def test_to_dict_and_summarize_shapes():
    """to_dict is JSON-embeddable and names offenders; summarize is a one-liner."""
    records = [
        _Rec(killed=True, failing_checks=["A"]),
        _Rec(killed=True, failing_checks=["A", "B"]),
    ]
    rep = per_check_discriminativeness_with_universe(records, all_check_commands=["A", "B", "C"])
    d = to_dict(rep)
    assert d["n_checks"] == 3 and d["n_weak"] == 1 and d["weak_checks"] == ["C"]
    assert d["checks"]["A"]["unique_kills"] == 1
    assert d["checks"]["B"]["redundant"] is True
    assert set(d.keys()) >= {
        "n_checks", "n_killed", "n_redundant", "n_weak", "discriminativeness",
        "redundant_checks", "weak_checks", "checks",
    }
    s = summarize(rep)
    assert "discriminativeness" in s and "weak" in s, s
    print("PASS test_to_dict_and_summarize_shapes")


def test_import_is_pure_stdlib_no_torch():
    """check_strength must import with zero ML deps — a fresh interpreter proves the contract.

    Checked in a clean subprocess so the result is independent of whatever else a shared pytest
    process already imported (e.g. a sibling test pulling in torch). It imports ONLY check_strength
    and asserts torch/numpy never landed in that process's sys.modules — the same purity pattern as
    tests/test_reward_dense.py::test_import_is_pure_stdlib_no_torch."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import check_strength; "
        "assert 'torch' not in sys.modules, 'check_strength import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'check_strength import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "check_strength import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_sole_killer_is_non_redundant()
    test_co_fire_only_check_is_redundant_not_weak()
    test_check_that_fires_on_nothing_is_weak()
    test_discriminativeness_fraction_is_correct()
    test_survived_mutants_carry_no_signal()
    test_killed_mutant_with_empty_failing_set_counts_but_attributes_nothing()
    test_empty_input_is_all_zero_no_div_by_zero()
    test_accepts_dict_and_attr_record_shapes()
    test_to_dict_and_summarize_shapes()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
