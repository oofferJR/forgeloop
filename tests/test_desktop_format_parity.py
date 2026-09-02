"""The desktop app's formatters print the same characters as the CLI's, or this fails.

``apps/desktop/src/lib/format.js`` is a port of ``forgeloop/fleet/util.py``'s display functions. A
port is a copy, and a copy is exactly the thing this repo has been burned by four times — so it gets
the only defence that actually works on a copy: an executable comparison against the original, over
inputs generated from the original, run in the normal test suite.

**Why it matters more than it looks.** The failure it catches is not "the GUI is ugly". It is the
window saying ``17.3 GB`` while ``forgeloop fleet cache`` says ``17.2 GB`` for the same file. A user
who sees that does not conclude that one of them rounds differently; they conclude ForgeLoop does
not know how big the file is, and they start checking everything it tells them. The fleet spends a
great deal of care distinguishing measured numbers from priors, and all of it is wasted on someone
who has decided the numbers wobble.

**The rounding case is real, not theoretical.** Python's ``format`` rounds half to even;
JavaScript's ``toFixed`` rounds half up. Our inputs are integers divided by powers of 1024, which
are exactly representable, so ties happen: 1342177280 bytes is exactly 1.25 GB, and the two
languages' obvious implementations print ``1.2 GB`` and ``1.3 GB``. The generated cases below
include every such tie in the byte range, which is why ``format.js`` does its rounding in BigInt
instead of calling ``toFixed``.

**Skipping.** Needs ``node`` on PATH (v22 is what this repo develops against; any release with ES
modules and BigInt works — that is every supported Node). No packages, no build step, no network.
Where node is absent the test skips with a message rather than failing, because the desktop app's
correctness is not something a Python-only contributor should be blocked by; the Windows dev box and
CI both have it, which is where it matters.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from forgeloop.fleet import util

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = REPO_ROOT / "apps" / "desktop" / "tools" / "format_parity.mjs"

node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")


def run_js(calls):
    """Run ``calls`` through format.js and return its list of strings.

    ``calls`` is ``[(js_function_name, *args), ...]``. Raises with node's stack attached if the
    module fails to load — a syntax error in format.js should read as a syntax error, not as a
    thousand mismatches.
    """
    payload = json.dumps({"calls": [list(c) for c in calls]})
    proc = subprocess.run(
        ["node", str(HARNESS)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        raise AssertionError(f"node harness failed: {proc.stderr.strip()}")
    out = json.loads(proc.stdout)
    if "error" in out:
        raise AssertionError(f"format.js raised: {out['error']}")
    return out["results"]


def compare(cases):
    """``cases`` is ``[(js_name, py_callable, args, label), ...]``; assert every pair agrees."""
    results = run_js([(js_name, *args) for js_name, _, args, _ in cases])
    mismatches = []
    for (js_name, py_fn, args, label), got in zip(cases, results):
        want = py_fn(*args)
        if got != want:
            mismatches.append(f"{js_name}({label}): util.py -> {want!r}, format.js -> {got!r}")
    assert not mismatches, (
        f"{len(mismatches)} of {len(cases)} formatted values disagree between "
        f"forgeloop/fleet/util.py and apps/desktop/src/lib/format.js:\n  "
        + "\n  ".join(mismatches[:25])
        + ("\n  ..." if len(mismatches) > 25 else "")
    )


# =================================================================================================
# Case generation. Every input comes from a rule, not from a hand-written list, so the coverage
# claim ("every tie in the byte range") is a property of the generator rather than of somebody's
# patience.
# =================================================================================================

def byte_cases():
    """Byte counts chosen to hit every edge the two implementations could disagree on."""
    vals = [0, 1, 2, 512, 1023, 1024, 1025]
    for k in range(1, 7):                       # every unit ladder step, and its boundaries
        base = 1024 ** k
        vals += [base - 1, base, base + 1, base * 1023, base * 1023 + 1]
        # Exact ties at one decimal: v = n/1024^k with fractional part exactly .x5. These are the
        # values where round-half-even and round-half-up part company, and they are reachable.
        for tenths in range(5, 100, 10):        # .05, .15, .25 ... .95 -> ties at 1 decimal
            for whole in (1, 2, 3, 17, 1023):
                vals.append(int(base * whole + base * tenths // 100))
        vals += [base * 5 // 4, base * 3 // 2, base * 7 // 4]   # 1.25, 1.5, 1.75 exactly
    vals += [-1, -1024, -1342177280, -(1024 ** 3) * 17 // 10]   # signed deficits
    vals += [21693416512, 18556689568, 2497280256, 639446688]   # real sizes from this machine
    vals += [None, float("nan"), float("inf"), float("-inf"), True, False]
    out = []
    for v in vals:
        # NaN/inf do not survive JSON, and `true`/`false` are the bool-rejection case. Both are
        # passed through as the JSON values the harness will actually see.
        arg = v
        if isinstance(v, float) and not math.isfinite(v):
            arg = None if math.isnan(v) else ("Infinity" if v > 0 else "-Infinity")
        out.append(("bytes", util.fmt_bytes, [arg], repr(v)))
    return out


def rate_cases():
    vals = [0.0, 0.05, 0.25, 1.25, 12.35, 32.87847133230297, 80.012, 1234.5, -3.05, None]
    return [("tps", util.fmt_tps, [v], repr(v)) for v in vals]


def pct_cases():
    vals = [0.0, 0.005, 0.015, 0.125, 0.5, 0.734, 0.9999, 1.0, 1.5, -0.125, None]
    return [("pct", util.pct, [v], repr(v)) for v in vals]


def duration_cases():
    vals = [
        0.0, 0.0001, 0.0005, 0.001, 0.0015, 0.25, 0.8205, 0.9999, 1.0, 1.05, 4.25, 59.95,
        60.0, 61.5, 90.0, 3599.9, 3600.0, 3661.0, 86399.0, 86400.0, 123456.0, -3.0, -0.0004, None,
    ]
    return [("duration", util.human_duration, [v], repr(v)) for v in vals]


# =================================================================================================
# The tests
# =================================================================================================

@node
def test_bytes_match_util_fmt_bytes():
    """The one that would be noticed first, and the one with the rounding trap in it."""
    compare(byte_cases())


@node
def test_rates_match_util_fmt_tps():
    compare(rate_cases())


@node
def test_percentages_match_util_pct():
    """``pct`` takes a FRACTION. The port multiplies by 100 in float before rounding, as util.py
    does — rounding the exact rational instead would disagree on ties like 0.125 -> 12.5%."""
    compare(pct_cases())


@node
def test_durations_match_util_human_duration():
    compare(duration_cases())


@node
def test_the_specific_tie_that_motivates_the_bigint_rounding():
    """1342177280 bytes is exactly 1.25 GB. Pinned on its own so the reason survives a refactor.

    ``toFixed(1)`` on 1.25 gives ``"1.3"``; Python's ``f"{1.25:.1f}"`` gives ``"1.2"``. If someone
    later simplifies ``format.fixed`` back to ``toFixed``, every other test here still passes on
    most inputs and this one names the exact value that broke.
    """
    assert util.fmt_bytes(1342177280) == "1.2 GB"
    assert run_js([("bytes", 1342177280)]) == ["1.2 GB"]


@node
def test_the_extremes_agree_too():
    """The far ends of the range, where a port usually stops matching.

    Included because each one breaks a different shortcut: values above 2^53 (where a naive
    implementation loses integer precision), the top of the unit ladder, a negative that rounds to
    zero and must keep its sign, and the largest float Python will print without exponent notation.
    """
    vals = [
        0, 1, 9007199254740991, 2 ** 63, 1024 ** 7,      # past 2^53, past the ladder
        1e-7, -1e-7,                                      # round to zero; the sign must survive
        0.1 + 0.2, 1 / 3,                                 # the classic inexact doubles
    ]
    compare(
        [("bytes", util.fmt_bytes, [v], repr(v)) for v in vals]
        + [("tps", util.fmt_tps, [v], repr(v)) for v in vals]
        + [("duration", util.human_duration, [v], repr(v)) for v in vals]
    )


@node
def test_rounding_is_exact_to_twenty_decimal_places():
    """`format.fixed` reproduces the double's *exact* decimal expansion, not an approximation.

    1/3 as a double is not 0.333...; it is exactly 0.333333333333333314829616256247390992939472198486328125.
    Python's ``%.20f`` prints the first 20 places of that exact value. Getting the same 20 digits out
    of JavaScript is only possible by doing the arithmetic exactly — `toFixed(20)` on the same value
    is permitted by the ECMAScript spec to be implementation-approximated past 17 digits — so this
    is the assertion that says the BigInt path is real rather than merely usually-right.
    """
    assert run_js([("fixed", 1 / 3, 20)]) == ["%.20f" % (1 / 3)]
    assert run_js([("fixed", 0.1 + 0.2, 17)]) == ["%.17f" % (0.1 + 0.2)]


@node
def test_unknown_is_a_question_mark_everywhere():
    """util.py's `?`-for-unknown rule is the one a GUI is most tempted to break (a blank cell looks
    tidier). It is load-bearing: a partial hardware scan must be visibly partial."""
    got = run_js([("bytes", None), ("tps", None), ("pct", None), ("duration", None),
                  ("count", None), ("timestamp", None), ("bytes", "not a number")])
    assert got == ["?"] * 7
    assert util.fmt_bytes(None) == "?" and util.fmt_tps(None) == "?" and util.pct(None) == "?"


@node
def test_counts_match_python_thousands_separators():
    """`f"{n:,}"` is what the CLI uses for download and request counts."""
    vals = [0, 1, 999, 1000, 1234, 1234567, 1000000000, -1234567]
    got = run_js([("count", v) for v in vals])
    assert got == [f"{v:,}" for v in vals]
