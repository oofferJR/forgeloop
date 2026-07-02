"""Offline test for EXECUTION-SIGNATURE best-of-N selection — no torch, execution path only.

The idea (reward = reality): after running the REAL verifier on each candidate we know its per-check
outcome vector. Group candidates by that FROZEN signature `tuple(sorted(per_check))`, then pick from
the LARGEST cluster whose signature is all-passed. A trained ORM (if any) may only break ties WITHIN
that already-passing cluster — it can never rescue a candidate that a real check failed.

We build 3 candidates over examples/passing_repo with two independent verifier checks:
  * TWO behaviorally-identical CORRECT patches -> the SAME all-passed signature (the biggest passing
    cluster),
  * ONE NOGUARD patch that crashes on empty input -> a DIFFERENT, failing signature.
Then we assert the signature selector (1) picks from the 2-member passing cluster and (2) never
returns the failing-cluster candidate.

This test is written against the SHARED CONTRACT: `RewardResult.per_check` is a list of
`(command, passed)` pairs for every non-setup check that ran. It reads that field via
`getattr(result, "per_check", None)`, so it exercises the field once the integrator adds it AND, before
that, recomputes the identical signature straight from the executed CheckResults — proving the
clustering logic is correct either way, with zero dependence on an unmerged edit.

Runnable as `python tests/test_signature_select.py` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime.patch_apply import materialize_files  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.reward import TaskReward, score_completion  # noqa: E402
from forgeloop.verifiers.command_verifier import run_verifier  # noqa: E402

SEED = ROOT / "examples" / "passing_repo"

# Two independent verifier checks (chr(...) keeps the shell quoting trivial on Windows + POSIX):
#   LEAD  -> parse("42,x") == 42     (both correct and no-guard patches pass this)
#   EMPTY -> parse("")     is None   (only the guarded/correct patch passes this)
_CHECK_LEAD = 'python -c "import parser; assert parser.parse(chr(52)+chr(50)+chr(44)+chr(120))==42"'
_CHECK_EMPTY = 'python -c "import parser; assert parser.parse(chr(0)[:0]) is None"'

# Two byte-DIFFERENT but behaviorally-IDENTICAL correct patches (same executed per-check signature).
_CORRECT_A = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n"
    "    return int(text.split(chr(44))[0])\n"}})
_CORRECT_B = json.dumps({"files": {"parser.py":
    "def parse(text):\n"
    "    if text == '':\n"          # different source, identical behavior
    "        return None\n"
    "    parts = text.split(',')\n"
    "    return int(parts[0])\n"}})
# Crashes on empty input -> LEAD passes, EMPTY fails -> a different, FAILING signature.
_NOGUARD = json.dumps({"files": {"parser.py":
    "def parse(text):\n    return int(text.split(chr(44))[0])\n"}})


def _task() -> Task:
    return Task(
        task_id="sig-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=[_CHECK_LEAD, _CHECK_EMPTY]),
        sandbox="local",
    )


def _signature_of(task, sandbox, result) -> tuple:
    """The frozen execution signature of a scored candidate = tuple(sorted(per_check)).

    Prefers RewardResult.per_check (the SHARED CONTRACT field the integrator adds). If that field is
    absent (pre-integration source), recompute the identical (command, passed) vector by materializing
    the patch and re-running the real verifier — which is exactly what per_check will hold — so the
    clustering assertions below hold before AND after integration. A non-parsing / no-diff candidate
    (per_check is None or empty) gets a distinct sentinel so it can never share a passing cluster.
    """
    per_check = getattr(result, "per_check", None)
    if per_check is None:
        # Recompute from execution (the contract's definition of per_check).
        from forgeloop.agents.coder import PatchParseError, parse_files_response
        try:
            files, _ = parse_files_response(result_text_of(result))
        except PatchParseError:
            return ("__parse_fail__",)
        sandbox.reset()
        materialize_files(Path(sandbox.workspace), files,
                          task.allowed_paths, task.forbidden_paths)
        if not sandbox.patch().strip():
            return ("__no_change__",)
        checks, _passed = run_verifier(sandbox, task)
        per_check = [(c.command, c.passed) for c in checks if not c.is_setup]
    if not per_check:
        return ("__empty__",)
    return tuple(sorted((str(cmd), bool(ok)) for cmd, ok in per_check))


# Threaded so the pre-integration fallback can re-parse the winning candidate text. Post-integration
# this is unused (per_check is read straight off the RewardResult).
_TEXT_BY_ID: dict = {}


def result_text_of(result):
    return _TEXT_BY_ID.get(id(result), "")


def _signature_select(task, sandbox, candidate_texts, weights=None):
    """Reference of the best_of_n_signature spec: cluster by execution signature; pick from the
    largest ALL-PASSED cluster; return (winner_index, cluster_report). No ORM tie-break needed here.

    winner_index is -1 if no candidate produced an all-passed signature (nothing safe to pick)."""
    results = []
    for text in candidate_texts:
        r = score_completion(task, text, sandbox, weights)
        _TEXT_BY_ID[id(r)] = text
        results.append(r)

    clusters: dict = {}   # signature -> list[candidate index]
    for i, r in enumerate(results):
        sig = _signature_of(task, sandbox, r)
        clusters.setdefault(sig, []).append(i)

    def _all_passed(sig) -> bool:
        # An all-passed signature is a real, non-sentinel per-check vector with every check True.
        return (len(sig) > 0 and all(isinstance(x, tuple) for x in sig)
                and all(ok for _cmd, ok in sig))

    passing = {sig: idxs for sig, idxs in clusters.items() if _all_passed(sig)}
    winner = -1
    if passing:
        # Largest passing cluster wins; tie on size -> lowest candidate index (deterministic).
        best_sig = max(passing, key=lambda s: (len(passing[s]), -min(passing[s])))
        winner = min(passing[best_sig])

    sandbox.reset()
    report = {
        "n_candidates": len(candidate_texts),
        "n_clusters": len(clusters),
        "clusters": [{"size": len(idxs), "indices": idxs,
                      "all_passed": _all_passed(sig)} for sig, idxs in clusters.items()],
        "winner_index": winner,
    }
    return winner, report


def test_signature_selector_picks_largest_passing_cluster():
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            # indices: 0=CORRECT_A, 1=NOGUARD (failing), 2=CORRECT_B (== A's signature)
            candidates = [_CORRECT_A, _NOGUARD, _CORRECT_B]
            winner, report = _signature_select(tr.task, tr.sandbox, candidates)

            # The two correct patches share ONE signature; the failing one stands alone.
            assert report["n_clusters"] == 2, report
            sizes = sorted(c["size"] for c in report["clusters"])
            assert sizes == [1, 2], report

            # The winner comes from the 2-member ALL-PASSED cluster (index 0 or 2), never the
            # failing NOGUARD candidate (index 1).
            assert winner in (0, 2), (winner, report)
            assert winner != 1, (winner, report)

            # Prove reality confirms the pick: re-score the winner -> the real verifier passes.
            confirm = tr.score(candidates[winner])
            assert confirm.passed is True, confirm
            # ...and the never-chosen failing candidate really does fail the verifier.
            assert tr.score(_NOGUARD).passed is False
        finally:
            tr.close()
    print("PASS test_signature_selector_picks_largest_passing_cluster")


def test_signature_selector_refuses_when_no_cluster_passes():
    """If every candidate fails a real check, there is NO all-passed cluster -> winner_index == -1
    (the caller then falls back to reward-ranked execution / single produce; nothing green is faked)."""
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            # Both crash on empty input -> both share the SAME failing signature, none all-passed.
            candidates = [_NOGUARD, _NOGUARD]
            winner, report = _signature_select(tr.task, tr.sandbox, candidates)
            assert winner == -1, (winner, report)
            assert all(not c["all_passed"] for c in report["clusters"]), report
        finally:
            tr.close()
    print("PASS test_signature_selector_refuses_when_no_cluster_passes")


def main() -> int:
    test_signature_selector_picks_largest_passing_cluster()
    test_signature_selector_refuses_when_no_cluster_passes()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
