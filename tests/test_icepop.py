"""OFFLINE unit tests for IcePop masking (GLM-5 arxiv 2602.15763; Ring-1T arxiv 2510.18855) —
forgeloop/training/icepop.py.

PURE stdlib target: icepop imports only the standard library, so these tests run with ZERO ML deps
(no torch/numpy). We test the hard mask DIRECTLY over synthetic per-token logprob lists — the exact
shape a GPU-box logger would feed from logged train/infer logprobs:

  * icepop_mask: an in-band token passes through with multiplier == rho (== exp(diff)); an
    out-of-band token — on EITHER side — is hard-ZEROED (mask, not a clip that saturates at the edge).
  * band selection: default symmetric [1/beta, beta]; explicit lo/hi override beta (asymmetric OK);
    half-specified band / invalid band / beta<=1 raise ValueError.
  * overflow safety: an astronomically large logprob diff (would overflow math.exp) and non-finite
    inputs are treated as out-of-band (masked), never crash.
  * report math: masked_fraction == n_masked / n_tokens; empty inputs -> 0 tokens, fraction 0.0.
  * mismatched input lengths raise ValueError (misaligned token streams must not be zipped short).
  * icepop_grpo_kwargs collects only the SET icepop_* knobs and omits unset (None) ones -> {} when
    none set (inert-today passthrough, mirroring dapo_grpo_kwargs).
  * import boundary: importing icepop does NOT drag in torch.

Runnable as `python tests/test_icepop.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import icepop  # noqa: E402
from forgeloop.training.icepop import (  # noqa: E402
    icepop_grpo_kwargs,
    icepop_mask,
    icepop_report,
)


def test_import_is_pure_stdlib_no_torch():
    """icepop must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY icepop and asserts torch/numpy never landed in sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import icepop; "
        "assert 'torch' not in sys.modules, 'icepop import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'icepop import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "icepop import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_in_band_token_passes_through_as_rho():
    """An in-band token's multiplier is its TRUE ratio rho = exp(lp_train - lp_infer), not 1.0."""
    # diff = -0.1  ->  rho = exp(-0.1) ~ 0.905, inside the default [0.5, 2.0] band (beta=2).
    mult, report = icepop_mask([-1.1], [-1.0])
    assert len(mult) == 1
    assert abs(mult[0] - math.exp(-0.1)) < 1e-12, mult
    assert report["n_masked"] == 0 and report["masked_fraction"] == 0.0

    # Perfect agreement (diff 0) -> rho exactly 1.0.
    mult2, report2 = icepop_mask([-2.0, -0.5], [-2.0, -0.5])
    assert mult2 == [1.0, 1.0], mult2
    assert report2["n_masked"] == 0

    # Exactly AT the band edges -> still in-band (lo <= rho <= hi is inclusive).
    log2 = math.log(2.0)
    mult3, _ = icepop_mask([0.0, 0.0], [log2, -log2], beta=2.0)  # diffs -log2, +log2 -> rho 0.5, 2.0
    assert abs(mult3[0] - 0.5) < 1e-12 and abs(mult3[1] - 2.0) < 1e-12, mult3
    print("PASS test_in_band_token_passes_through_as_rho")


def test_out_of_band_zeroed_both_sides():
    """Out-of-band ratios are hard-ZEROED on BOTH sides — a mask (0), never a clip (band edge)."""
    log3 = math.log(3.0)
    # diffs: +log3 (rho=3 > hi=2, masked), -log3 (rho=1/3 < lo=0.5, masked), 0 (rho=1, kept).
    mult, report = icepop_mask([log3, -log3, 0.0], [0.0, 0.0, 0.0], beta=2.0)
    assert mult[0] == 0.0, ("upper out-of-band must be ZERO, not clipped to hi", mult)
    assert mult[1] == 0.0, ("lower out-of-band must be ZERO, not clipped to lo", mult)
    assert mult[2] == 1.0, mult
    assert report["n_tokens"] == 3 and report["n_masked"] == 2
    assert abs(report["masked_fraction"] - 2.0 / 3.0) < 1e-12, report
    print("PASS test_out_of_band_zeroed_both_sides")


def test_beta_band_vs_explicit_lo_hi():
    """Default band is the symmetric [1/beta, beta]; explicit lo/hi override it (asymmetric OK)."""
    # rho = 3 (diff = log 3): masked under beta=2 ([0.5, 2])...
    log3 = math.log(3.0)
    mult_beta, report_beta = icepop_mask([log3], [0.0], beta=2.0)
    assert mult_beta == [0.0]
    assert report_beta["band"] == (0.5, 2.0), report_beta
    # ...but KEPT under the original Ring-1T explicit [0.5, 5.0] band (beta ignored when lo/hi set).
    mult_exp, report_exp = icepop_mask([log3], [0.0], beta=2.0, lo=0.5, hi=5.0)
    assert abs(mult_exp[0] - 3.0) < 1e-12, mult_exp
    assert report_exp["band"] == (0.5, 5.0), report_exp

    # And rho = 0.4 shows the asymmetry cuts low: masked under [0.5, 5.0] though 0.4 > 1/5.
    mult_lo, _ = icepop_mask([math.log(0.4)], [0.0], lo=0.5, hi=5.0)
    assert mult_lo == [0.0], mult_lo

    # Wider beta keeps what a narrow beta masks.
    mult_wide, _ = icepop_mask([log3], [0.0], beta=4.0)
    assert abs(mult_wide[0] - 3.0) < 1e-12, mult_wide
    print("PASS test_beta_band_vs_explicit_lo_hi")


def test_invalid_band_raises():
    """Half-specified lo/hi, non-positive lo, hi<=lo, and beta<=1 are wiring bugs -> ValueError."""
    for kwargs in (
        dict(lo=0.5),                 # half-specified band (hi missing)
        dict(hi=5.0),                 # half-specified band (lo missing)
        dict(lo=0.0, hi=5.0),         # lo == 0 silently disables the lower mask -> rejected
        dict(lo=-1.0, hi=5.0),        # negative ratio bound is meaningless
        dict(lo=2.0, hi=2.0),         # empty band
        dict(lo=3.0, hi=2.0),         # inverted band
        dict(beta=1.0),               # 1/beta == beta -> no band
        dict(beta=0.5),               # 1/beta > beta -> inverted
        dict(beta=-2.0),
    ):
        try:
            icepop_mask([0.0], [0.0], **kwargs)
            raise AssertionError(f"expected ValueError for {kwargs}")
        except ValueError:
            pass
    print("PASS test_invalid_band_raises")


def test_overflow_and_nonfinite_are_masked_not_crashed():
    """Extreme logprob diffs (math.exp would overflow) and nan/inf inputs -> masked, never raised."""
    # diff = 1e6: math.exp(1e6) overflows — the band test happens in LOG space, so it's just masked.
    mult, report = icepop_mask([1e6, -1e6, 0.0], [0.0, 0.0, 0.0], beta=2.0)
    assert mult == [0.0, 0.0, 1.0], mult
    assert report["n_masked"] == 2

    # Bare-metal confirmation the guard is load-bearing: a naive exp would have overflowed.
    try:
        math.exp(1e6)
        raise AssertionError("expected math.exp(1e6) to raise OverflowError")
    except OverflowError:
        pass

    # Non-finite logprobs (nan / +-inf) -> non-finite diff -> masked, not raised.
    nan, inf = float("nan"), float("inf")
    mult2, report2 = icepop_mask([nan, inf, -inf, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert mult2 == [0.0, 0.0, 0.0, 1.0], mult2
    assert report2["n_masked"] == 3

    # inf - inf -> nan diff -> masked.
    mult3, _ = icepop_mask([inf], [inf])
    assert mult3 == [0.0], mult3
    print("PASS test_overflow_and_nonfinite_are_masked_not_crashed")


def test_masked_fraction_math_and_empty_inputs():
    """masked_fraction == n_masked / n_tokens; empty inputs -> ([], n_tokens=0, fraction 0.0)."""
    # 1 of 4 out-of-band -> fraction 0.25.
    big = math.log(10.0)
    mult, report = icepop_mask([big, 0.0, 0.1, -0.1], [0.0, 0.0, 0.0, 0.0], beta=2.0)
    assert report["n_tokens"] == 4 and report["n_masked"] == 1
    assert abs(report["masked_fraction"] - 0.25) < 1e-12, report
    assert len(mult) == 4

    # All masked -> 1.0; none masked -> 0.0.
    _, r_all = icepop_mask([big, big], [0.0, 0.0], beta=2.0)
    assert r_all["masked_fraction"] == 1.0
    _, r_none = icepop_mask([0.0, 0.0], [0.0, 0.0], beta=2.0)
    assert r_none["masked_fraction"] == 0.0

    # Empty inputs: no tokens, fraction 0.0 (no divide-by-zero), empty multipliers.
    mult_e, r_e = icepop_mask([], [])
    assert mult_e == []
    assert r_e["n_tokens"] == 0 and r_e["n_masked"] == 0 and r_e["masked_fraction"] == 0.0
    assert r_e["band"] == (0.5, 2.0), r_e
    print("PASS test_masked_fraction_math_and_empty_inputs")


def test_length_mismatch_raises():
    """A train/infer length mismatch raises (misaligned token streams must not be zipped short)."""
    try:
        icepop_mask([0.0, 0.0], [0.0])
        raise AssertionError("expected ValueError for length mismatch")
    except ValueError:
        pass
    try:
        icepop_mask([], [0.0])
        raise AssertionError("expected ValueError for length mismatch (empty vs non-empty)")
    except ValueError:
        pass
    print("PASS test_length_mismatch_raises")


def test_icepop_report_convenience_matches_mask():
    """icepop_report returns exactly the report half of icepop_mask (same args, same numbers)."""
    lp_t = [math.log(10.0), 0.0, -0.2]
    lp_i = [0.0, 0.0, 0.0]
    _, report_from_mask = icepop_mask(lp_t, lp_i, beta=2.0)
    report = icepop_report(lp_t, lp_i, beta=2.0)
    assert report == report_from_mask, (report, report_from_mask)
    assert abs(report["masked_fraction"] - 1.0 / 3.0) < 1e-12, report
    print("PASS test_icepop_report_convenience_matches_mask")


class _Cfg:
    """Minimal stand-in for TrainConfig carrying only the icepop_* passthrough fields."""

    def __init__(self, **kw):
        # Defaults mirror the OFF-by-default (None) TrainConfig additions.
        self.icepop_beta = None
        self.icepop_lo = None
        self.icepop_hi = None
        for k, v in kw.items():
            setattr(self, k, v)


def test_icepop_grpo_kwargs_omits_unset():
    """Only SET (non-None) knobs are forwarded; none set -> {} (inert-today passthrough)."""
    assert icepop_grpo_kwargs(_Cfg()) == {}

    out = icepop_grpo_kwargs(_Cfg(icepop_beta=2.0))
    assert out == {"icepop_beta": 2.0}, out
    assert "icepop_lo" not in out and "icepop_hi" not in out

    out2 = icepop_grpo_kwargs(_Cfg(icepop_lo=0.5, icepop_hi=5.0))
    assert out2 == {"icepop_lo": 0.5, "icepop_hi": 5.0}, out2

    # An object with NO icepop_* attributes at all (today's real TrainConfig) -> {} via getattr default.
    class _Bare:
        pass

    assert icepop_grpo_kwargs(_Bare()) == {}
    print("PASS test_icepop_grpo_kwargs_omits_unset")


def test_off_is_byte_identical():
    """The additive-safety contract: this module never touches rewards, and unset passthrough knobs
    forward NOTHING — so with IcePop unwired/off, the training path is byte-identical to today."""
    # No reward-shaping surface exists at all: the public API consumes logprobs only.
    assert not hasattr(icepop, "apply_icepop_to_rewards")
    # And the passthrough contributes zero kwargs when nothing is set.
    assert icepop_grpo_kwargs(_Cfg()) == {}
    print("PASS test_off_is_byte_identical")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_in_band_token_passes_through_as_rho()
    test_out_of_band_zeroed_both_sides()
    test_beta_band_vs_explicit_lo_hi()
    test_invalid_band_raises()
    test_overflow_and_nonfinite_are_masked_not_crashed()
    test_masked_fraction_math_and_empty_inputs()
    test_length_mismatch_raises()
    test_icepop_report_convenience_matches_mask()
    test_icepop_grpo_kwargs_omits_unset()
    test_off_is_byte_identical()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
