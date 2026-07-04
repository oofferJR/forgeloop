"""OFFLINE unit tests for execution-signature MinHash near-dup dedup (Upgrade 4).

PURE stdlib target: forgeloop/training/sig_dedup.py imports only hashlib/zlib/re, so these tests run
with ZERO ML deps (no torch/numpy). We test the MinHash math and the greedy dedup DIRECTLY over
hand-crafted patch texts and executed per-check signatures — the exact shapes
RewardResult.per_check (the shared contract) and harvested SFT rows carry at runtime.

What we prove (all grounded in real artifacts — patch bytes + executed outcomes, never a model):
  * identical texts -> Jaccard estimate ~1.0 and collapse to a single kept item.
  * a small edit stays ABOVE threshold (a near-dup) and is dropped; a genuinely DISTINCT text is
    kept — this is the win exact-hash dedup (dataset_filter) misses.
  * threshold monotonicity: a HIGHER threshold keeps MORE items (stricter "near").
  * MinHash is DETERMINISTIC: same input -> byte-identical sketch across repeated calls / a fresh
    interpreter (no RNG, no wall-clock, no set-order dependence).
  * empty input -> ([], []); empty text -> empty shingles -> sentinel sketch.
  * exec_signature_key prefers the EXECUTED per_check signature, else falls back to patch text.
  * import boundary: importing sig_dedup does NOT drag in torch/numpy (subprocess purity test).

Runnable as `python tests/test_sig_dedup.py` (prints ALL PASS, exits non-zero on failure) and
pytest-discoverable (module-level test_* functions)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import sig_dedup  # noqa: E402
from forgeloop.training.sig_dedup import (  # noqa: E402
    dedup_by_minhash,
    exec_signature_key,
    jaccard_estimate,
    minhash,
    shingles,
)

# A clean, honest patch (the baseline "fix"). Two trajectories emitting this exact patch are
# byte-identical clones; a whitespace-only reformat of it is a NEAR-dup; an unrelated patch is not.
_PATCH_A = (
    "--- a/parser.py\n"
    "+++ b/parser.py\n"
    "@@ -1,3 +1,4 @@\n"
    " def parse(x):\n"
    "-    return None\n"
    "+    if not x:\n"
    "+        return []\n"
    "+    return x.split()\n"
)

# _PATCH_A with ONE token changed (a renamed local `x` -> `s` on the signature line only): a
# near-duplicate that exact-hash dedup would keep but MinHash should catch.
_PATCH_A_NEAR = _PATCH_A.replace("def parse(x):", "def parse(s):")

# A genuinely different fix to a different file — must be KEPT.
_PATCH_B = (
    "--- a/math_utils.py\n"
    "+++ b/math_utils.py\n"
    "@@ -10,2 +10,5 @@\n"
    " def clamp(v, lo, hi):\n"
    "-    return v\n"
    "+    if v < lo:\n"
    "+        return lo\n"
    "+    if v > hi:\n"
    "+        return hi\n"
    "+    return v\n"
)


def test_import_is_pure_stdlib_no_torch():
    """sig_dedup must be importable with zero ML deps — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported (e.g. test_hf_local pulls in torch). A clean subprocess
    is the honest test of the purity contract."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import sig_dedup; "
        "assert 'torch' not in sys.modules, 'sig_dedup import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'sig_dedup import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "sig_dedup import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_identical_text_jaccard_is_one_and_collapses():
    """Two byte-identical patches: Jaccard estimate 1.0, and dedup collapses them to one kept."""
    sig1 = minhash(shingles(_PATCH_A))
    sig2 = minhash(shingles(_PATCH_A))
    assert jaccard_estimate(sig1, sig2) == 1.0, jaccard_estimate(sig1, sig2)

    kept, dropped = dedup_by_minhash([_PATCH_A, _PATCH_A, _PATCH_A], threshold=0.8)
    assert kept == [_PATCH_A], kept          # first occurrence kept
    assert dropped == [_PATCH_A, _PATCH_A]   # the two later clones dropped
    print("PASS test_identical_text_jaccard_is_one_and_collapses")


def test_small_edit_is_near_dup_and_dropped_distinct_is_kept():
    """A one-token edit stays above threshold (dropped as near-dup); a distinct patch is kept."""
    # The near-dup shares almost all shingles with _PATCH_A -> high Jaccard.
    j_near = jaccard_estimate(minhash(shingles(_PATCH_A)), minhash(shingles(_PATCH_A_NEAR)))
    j_dist = jaccard_estimate(minhash(shingles(_PATCH_A)), minhash(shingles(_PATCH_B)))
    assert j_near > 0.8 > j_dist, (j_near, j_dist)

    kept, dropped = dedup_by_minhash([_PATCH_A, _PATCH_A_NEAR, _PATCH_B], threshold=0.8)
    assert kept == [_PATCH_A, _PATCH_B], kept   # near-dup collapsed, distinct survives
    assert dropped == [_PATCH_A_NEAR], dropped
    print("PASS test_small_edit_is_near_dup_and_dropped_distinct_is_kept")


def test_threshold_monotonicity_higher_keeps_more():
    """Higher threshold => stricter 'near' => FEWER dropped => MORE kept (monotone)."""
    items = [_PATCH_A, _PATCH_A_NEAR, _PATCH_B]
    kept_lo, _ = dedup_by_minhash(items, threshold=0.5)   # loose: near-dup dropped
    kept_hi, _ = dedup_by_minhash(items, threshold=0.99)  # strict: near-dup survives

    assert len(kept_hi) >= len(kept_lo), (len(kept_lo), len(kept_hi))
    assert len(kept_lo) == 2 and kept_lo == [_PATCH_A, _PATCH_B], kept_lo
    assert len(kept_hi) == 3, kept_hi  # nothing quite reaches 0.99 similarity -> all kept

    # Sweep a range and assert kept-count never DECREASES as threshold rises.
    counts = [len(dedup_by_minhash(items, threshold=t)[0])
              for t in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)]
    assert counts == sorted(counts), counts
    print("PASS test_threshold_monotonicity_higher_keeps_more")


def test_minhash_is_deterministic_across_calls_and_processes():
    """Same input -> identical sketch on repeated calls AND in a fresh interpreter (no RNG)."""
    a = minhash(shingles(_PATCH_A), num_perm=64, seed=0)
    b = minhash(shingles(_PATCH_A), num_perm=64, seed=0)
    assert a == b, "MinHash must be deterministic within a process"

    # A different seed generically yields a different sketch (different hash family).
    c = minhash(shingles(_PATCH_A), num_perm=64, seed=1)
    assert c != a, "different seed should give a different sketch"

    # Cross-process determinism: recompute the first slot in a clean interpreter and compare.
    import subprocess

    probe = (
        "import sys; from pathlib import Path; sys.path.insert(0, r'%s'); "
        "from forgeloop.training.sig_dedup import minhash, shingles; "
        "patch = %r; "
        "print(minhash(shingles(patch), num_perm=64, seed=0)[0])"
    ) % (str(ROOT), _PATCH_A)
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert int(proc.stdout.strip()) == a[0], (proc.stdout.strip(), a[0])
    print("PASS test_minhash_is_deterministic_across_calls_and_processes")


def test_empty_inputs():
    """Empty item list -> ([], []); empty text -> empty shingles -> all-sentinel sketch."""
    assert dedup_by_minhash([]) == ([], [])

    assert shingles("") == set()
    assert shingles("   \n\t ") == set()  # whitespace-only normalizes to empty
    empty_sig = minhash(set())
    assert len(empty_sig) == 64 and all(v == empty_sig[0] for v in empty_sig), empty_sig
    # Two empty sketches compare as identical (Jaccard of two empty sets is 1.0).
    assert jaccard_estimate(empty_sig, minhash(set())) == 1.0

    # A list of empty-text items collapses to one (they are all "identical" empties).
    kept, dropped = dedup_by_minhash(["", "", ""], threshold=0.8)
    assert kept == [""] and dropped == ["", ""], (kept, dropped)
    print("PASS test_empty_inputs")


def test_shingles_short_text_and_normalization():
    """k-shingles: text shorter than k is one shingle; whitespace normalization is applied."""
    assert shingles("ab", k=5) == {"ab"}          # shorter than k -> whole string
    assert shingles("abcdef", k=5) == {"abcde", "bcdef"}
    # CRLF / doubled spaces / trailing whitespace normalize identically -> same shingle set.
    assert shingles("a  b\r\nc") == shingles("a b c")
    print("PASS test_shingles_short_text_and_normalization")


def test_exec_signature_key_prefers_executed_signature():
    """exec_signature_key uses the EXECUTED per_check signature when present, else the patch text."""
    # Two rows with DIFFERENT patch text but the SAME executed per-check outcome -> same key.
    row1 = {"patch": _PATCH_A, "per_check": [("pytest -q", True), ("ruff", True)]}
    row2 = {"patch": _PATCH_B, "per_check": [("ruff", True), ("pytest -q", True)]}  # reordered
    assert exec_signature_key(row1) == exec_signature_key(row2), "same executed sig -> same key"
    # Order-insensitive frozen tuple of (str(command), bool(passed)).
    assert exec_signature_key(row1) == (("pytest -q", True), ("ruff", True))

    # A DIFFERENT executed signature -> different key even with identical patch text.
    row3 = {"patch": _PATCH_A, "per_check": [("pytest -q", True), ("ruff", False)]}
    assert exec_signature_key(row1) != exec_signature_key(row3)

    # No per_check recorded -> fall back to patch text (today's harvested SFT rows).
    row_no_sig = {"patch": _PATCH_A}
    assert exec_signature_key(row_no_sig) == _PATCH_A
    # completion / fixed_patch fallbacks in order.
    assert exec_signature_key({"completion": "COMPLETION"}) == "COMPLETION"
    assert exec_signature_key({"fixed_patch": "FIXED"}) == "FIXED"
    # Malformed per_check falls through to patch text without raising.
    assert exec_signature_key({"per_check": "not-a-list", "patch": _PATCH_A}) == _PATCH_A
    # Non-dict row returned as-is.
    assert exec_signature_key(_PATCH_A) == _PATCH_A
    print("PASS test_exec_signature_key_prefers_executed_signature")


def test_dedup_by_exec_signature_collapses_same_behavior():
    """Dedup keyed by exec_signature_key collapses rows that made the SAME checks pass (real behavior)."""
    # row1 and row2 differ in patch text but executed identically -> near-dup by execution.
    row1 = {"patch": _PATCH_A, "per_check": [("pytest -q", True), ("ruff", True)]}
    row2 = {"patch": _PATCH_B, "per_check": [("pytest -q", True), ("ruff", True)]}
    # row3 executed differently -> kept.
    row3 = {"patch": _PATCH_B, "per_check": [("pytest -q", False), ("ruff", True)]}

    kept, dropped = dedup_by_minhash([row1, row2, row3], key=exec_signature_key, threshold=0.8)
    assert kept == [row1, row3], kept       # row2 collapsed into row1 (same executed signature)
    assert dropped == [row2], dropped
    print("PASS test_dedup_by_exec_signature_collapses_same_behavior")


def test_flipped_check_signatures_are_kept_not_conflated():
    """REGRESSION (Batch-6 finding): a STRUCTURED exec signature is a discrete label, not free text.

    Two trajectories that ran the SAME commands but made DIFFERENT checks pass/fail differ TOTALLY,
    even though the joined command string changes by ~1 char (True->False). Char-shingle MinHash
    Jaccard measures ~0.86-0.91 for such a pair (> the 0.8 threshold) and would WRONGLY collapse
    them; exec_signature_key returns a tuple, so dedup_by_minhash must bucket structured keys by
    EXACT equality and KEEP both. This guards the documented grounding: 'trajectories that made
    DIFFERENT checks pass/fail must NOT collapse.'"""
    commands = [("pytest tests/test_core.py", True),
                ("pytest tests/test_edge.py", True),
                ("ruff", True)]
    # Same commands; ONE check (test_edge) flips True -> False. Distinct executed behavior.
    row_all_pass = {"patch": _PATCH_A, "per_check": commands}
    row_edge_fail = {"patch": _PATCH_A,
                     "per_check": [("pytest tests/test_core.py", True),
                                   ("pytest tests/test_edge.py", False),  # flipped
                                   ("ruff", True)]}

    # Sanity: the char-shingle Jaccard of the two joined signatures IS above the 0.8 threshold, i.e.
    # the OLD text-based path would have conflated them. This is exactly the bug being regressed.
    j = jaccard_estimate(
        minhash(shingles("\x1e".join(str(x) for x in exec_signature_key(row_all_pass)))),
        minhash(shingles("\x1e".join(str(x) for x in exec_signature_key(row_edge_fail)))))
    assert j > 0.8, ("precondition: the flipped-signature pair is fuzzy-similar (this is why exact "
                     "equality is required)", j)

    # The FIX: structured keys are exact-matched -> both KEPT at the default 0.8 threshold.
    kept, dropped = dedup_by_minhash([row_all_pass, row_edge_fail],
                                     key=exec_signature_key, threshold=0.8)
    assert kept == [row_all_pass, row_edge_fail], kept
    assert dropped == [], dropped

    # An all-PASS vs all-FAIL pair on the SAME commands: maximally different behavior, tiny text
    # delta — must also both be kept.
    row_all_fail = {"patch": _PATCH_A,
                    "per_check": [(c, False) for c, _ in commands]}
    kept2, dropped2 = dedup_by_minhash([row_all_pass, row_all_fail],
                                       key=exec_signature_key, threshold=0.8)
    assert kept2 == [row_all_pass, row_all_fail], kept2
    assert dropped2 == [], dropped2

    # Even at a permissive threshold (structured keys ignore the threshold — always exact), still kept.
    kept3, _ = dedup_by_minhash([row_all_pass, row_edge_fail, row_all_fail],
                                key=exec_signature_key, threshold=0.1)
    assert kept3 == [row_all_pass, row_edge_fail, row_all_fail], kept3

    # And a TRUE structural duplicate (identical executed signature, different patch text) still
    # collapses — the fix removes false-conflation without disabling real dedup.
    row_all_pass_dup = {"patch": _PATCH_B, "per_check": commands}  # same signature, other patch
    kept4, dropped4 = dedup_by_minhash([row_all_pass, row_all_pass_dup],
                                       key=exec_signature_key, threshold=0.8)
    assert kept4 == [row_all_pass], kept4
    assert dropped4 == [row_all_pass_dup], dropped4
    print("PASS test_flipped_check_signatures_are_kept_not_conflated")


def test_structured_and_text_keys_do_not_cross_collapse():
    """A mixed buffer (some rows carry per_check -> structured key, some fall back to patch text ->
    str key) must dedup each family in its own bucket: a structured signature is never near-matched
    against a text key. This is the per-item dispatch the fix guarantees."""
    commands = [("pytest -q", True), ("ruff", True)]
    row_struct_a = {"patch": _PATCH_A, "per_check": commands}
    row_struct_a_dup = {"patch": _PATCH_B, "per_check": commands}   # same sig -> collapses into a
    row_text_only = {"patch": _PATCH_A}                              # no per_check -> keyed on _PATCH_A
    row_text_only_dup = {"patch": _PATCH_A}                          # exact text dup of the above

    kept, dropped = dedup_by_minhash(
        [row_struct_a, row_struct_a_dup, row_text_only, row_text_only_dup],
        key=exec_signature_key, threshold=0.8)
    # struct_a keeps (its dup drops); the first text-only row keeps (its exact text dup drops).
    assert kept == [row_struct_a, row_text_only], kept
    assert dropped == [row_struct_a_dup, row_text_only_dup], dropped
    print("PASS test_structured_and_text_keys_do_not_cross_collapse")


def test_order_preserving_and_stable():
    """kept is input order with near-dups removed; the FIRST of a near-dup family survives."""
    items = [_PATCH_B, _PATCH_A, _PATCH_A_NEAR, _PATCH_A, _PATCH_B]
    kept, dropped = dedup_by_minhash(items, threshold=0.8)
    # First _PATCH_B, first _PATCH_A kept; the rest are near/exact dups of an earlier kept item.
    assert kept == [_PATCH_B, _PATCH_A], kept
    assert dropped == [_PATCH_A_NEAR, _PATCH_A, _PATCH_B], dropped
    print("PASS test_order_preserving_and_stable")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_identical_text_jaccard_is_one_and_collapses()
    test_small_edit_is_near_dup_and_dropped_distinct_is_kept()
    test_threshold_monotonicity_higher_keeps_more()
    test_minhash_is_deterministic_across_calls_and_processes()
    test_empty_inputs()
    test_shingles_short_text_and_normalization()
    test_exec_signature_key_prefers_executed_signature()
    test_dedup_by_exec_signature_collapses_same_behavior()
    test_flipped_check_signatures_are_kept_not_conflated()
    test_structured_and_text_keys_do_not_cross_collapse()
    test_order_preserving_and_stable()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
