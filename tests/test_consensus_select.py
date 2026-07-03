"""Offline test for HIDDEN-CHECK CodeT CONSENSUS best-of-N selection — no torch, execution only.

The idea (reward = reality, hardened): CodeT (2207.10397) scores a consensus set by how many
candidates AGREE on the executed test outcomes. We adopt the EXECUTION half over the HELD-OUT
(hidden) checks only — agreement the coder could not have fabricated, because hidden checks are never
shown to it. Group candidates by their frozen hidden sub-signature, score each group |group| *
(#hidden passed), pick the top hidden-PASSING group's lowest-index member, and RE-EXECUTE it. A lone
candidate that passes every VISIBLE check but trips a HIDDEN one is visible-overfit: it sits in its
own singleton hidden group and is out-voted — never chosen.

Setup over examples/passing_repo with ONE visible + ONE hidden check:
  * VISIBLE  LEAD  -> parse("42,x") == 42   (correct AND no-guard patches pass this)
  * HIDDEN   EMPTY -> parse("")     is None (only the guarded/correct patches pass this)

Candidates:
  * TWO byte-different but behaviorally-IDENTICAL correct patches -> the SAME hidden signature
    (EMPTY passes) => the 2-member consensus set that agrees on the held-out outcome,
  * ONE NOGUARD patch -> passes VISIBLE LEAD, FAILS HIDDEN EMPTY => a lone visible-overfit candidate
    in its own singleton, hidden-FAILING group.

We assert the consensus selector (1) picks a member of the 2-member hidden-passing set, (2) never
returns the visible-overfit NOGUARD candidate, (3) returns -1 (fallback) when the task declares NO
hidden checks, and (4) returns -1 when no candidate passes the hidden check. Plus the stdlib-purity
subprocess test.

Runnable as `python tests/test_consensus_select.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.consensus_select import best_of_n_consensus  # noqa: E402
from forgeloop.training.reward import TaskReward  # noqa: E402

SEED = ROOT / "examples" / "passing_repo"

# chr(...) keeps shell quoting trivial on Windows + POSIX (mirrors tests/test_signature_select.py):
#   LEAD  (visible) -> parse("42,x") == 42     both correct + no-guard patches pass
#   EMPTY (hidden)  -> parse("")     is None   only the guarded/correct patch passes
_VIS_LEAD = 'python -c "import parser; assert parser.parse(chr(52)+chr(50)+chr(44)+chr(120))==42"'
_HID_EMPTY = 'python -c "import parser; assert parser.parse(chr(0)[:0]) is None"'

# Two byte-DIFFERENT but behaviorally-IDENTICAL correct patches (same executed HIDDEN signature).
_CORRECT_A = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n"
    "    return int(text.split(chr(44))[0])\n"}})
_CORRECT_B = json.dumps({"files": {"parser.py":
    "def parse(text):\n"
    "    if text == '':\n"          # different source, identical behavior
    "        return None\n"
    "    parts = text.split(',')\n"
    "    return int(parts[0])\n"}})
# Crashes on empty input -> VISIBLE LEAD passes, HIDDEN EMPTY fails -> visible-overfit singleton.
_NOGUARD = json.dumps({"files": {"parser.py":
    "def parse(text):\n    return int(text.split(chr(44))[0])\n"}})


def _task(hidden: bool = True) -> Task:
    """Task over the passing repo. hidden=True adds the held-out EMPTY check; hidden=False leaves the
    verifier with visible checks only (the no-hidden fallback case)."""
    return Task(
        task_id="consensus-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(
            checks=[_VIS_LEAD],
            hidden_checks=[_HID_EMPTY] if hidden else [],
        ),
        sandbox="local",
    )


def test_consensus_picks_hidden_passing_set_over_visible_overfit():
    """The 2-member set that AGREES on passing the HIDDEN check wins; the lone NOGUARD candidate that
    passes the visible check but FAILS the hidden one is never chosen. (Real LocalSandbox mini case.)"""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(hidden=True), Path(td))
        try:
            # indices: 0=CORRECT_A, 1=NOGUARD (visible-overfit), 2=CORRECT_B (== A's hidden signature)
            candidates = [_CORRECT_A, _NOGUARD, _CORRECT_B]
            winner, report = best_of_n_consensus(tr.task, tr.sandbox, candidates)

            # Two hidden signatures: {A,B} agree (EMPTY passes), NOGUARD stands alone (EMPTY fails).
            assert report["n_groups"] == 2, report
            sizes = sorted(g["size"] for g in report["groups"])
            assert sizes == [1, 2], report

            # Exactly ONE group passes all hidden checks and it is the 2-member consensus set.
            passing = [g for g in report["groups"] if g["all_hidden_passed"]]
            assert len(passing) == 1 and passing[0]["size"] == 2, report

            # Winner is a member of the hidden-passing consensus set (index 0 or 2), NOT NOGUARD (1).
            assert winner in (0, 2), (winner, report)
            assert winner != 1, (winner, report)

            # Reality confirms it: re-score the winner -> the real verifier (visible+hidden) passes.
            confirm = tr.score(candidates[winner])
            assert confirm.passed is True, confirm
            # ...and the never-chosen visible-overfit candidate really is FAILED (hidden trips it).
            overfit = tr.score(_NOGUARD)
            assert overfit.passed is False, overfit
            assert overfit.components.get("overfit_flag") is True, overfit.components
        finally:
            tr.close()
    print("PASS test_consensus_picks_hidden_passing_set_over_visible_overfit")


def test_consensus_returns_minus_one_when_no_hidden_checks():
    """No held-out checks declared -> there is no hidden consensus to trust -> winner_index == -1 so
    the caller falls back to best_of_n_execution (never fabricates a green from visible agreement)."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(hidden=False), Path(td))
        try:
            # Both correct patches: they'd agree on the VISIBLE outcome, but with no hidden checks
            # there is nothing held-out to corroborate -> refuse and defer to the caller's fallback.
            winner, report = best_of_n_consensus(tr.task, tr.sandbox, [_CORRECT_A, _CORRECT_B])
            assert winner == -1, (winner, report)
            # Every candidate contributed NO hidden signature -> all counted as no-signature.
            assert report["n_no_signature"] == 2, report
            assert report["n_groups"] == 0, report
        finally:
            tr.close()
    print("PASS test_consensus_returns_minus_one_when_no_hidden_checks")


def test_consensus_returns_minus_one_when_none_pass_hidden():
    """If every candidate FAILS the hidden check, no consensus set passes the held-out signature ->
    winner_index == -1 (fallback). A set that agrees on being WRONG must never be selected."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(hidden=True), Path(td))
        try:
            # Both NOGUARD: they SHARE a hidden signature (EMPTY fails) — a corroborated-wrong set.
            # It agrees, but on FAILING the hidden check, so it is NOT eligible to win.
            winner, report = best_of_n_consensus(tr.task, tr.sandbox, [_NOGUARD, _NOGUARD])
            assert winner == -1, (winner, report)
            assert report["n_groups"] == 1, report            # they cluster together...
            assert all(not g["all_hidden_passed"] for g in report["groups"]), report  # ...but fail hidden
        finally:
            tr.close()
    print("PASS test_consensus_returns_minus_one_when_none_pass_hidden")


def test_import_is_pure_stdlib_no_torch():
    """consensus_select must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY consensus_select and asserts torch/numpy never landed in sys.modules."""
    probe = (
        "import sys; "
        "from forgeloop.training import consensus_select; "
        "assert 'torch' not in sys.modules, 'consensus_select import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'consensus_select import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "consensus_select import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_consensus_picks_hidden_passing_set_over_visible_overfit()
    test_consensus_returns_minus_one_when_no_hidden_checks()
    test_consensus_returns_minus_one_when_none_pass_hidden()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
