"""Hidden-check CodeT consensus selection — dual-execution agreement over the HELD-OUT signature.

**reward = reality**, hardened against visible-test-overfit. This is the EXECUTION half of CodeT
(arxiv 2207.10397): among N candidate patches, candidates that AGREE on the executed outcomes of the
HELD-OUT (hidden) checks corroborate one another. CodeT scores a consensus set by ``|set| * |tests
the set agrees on passing|``; we adopt exactly that — a *dual-execution-agreement* score over the
hidden sub-signature — and DROP CodeMonkeys' learned model selector entirely. No model ever decides
pass/fail here: every candidate is really executed by the real verifier, the consensus is over the
EXECUTED per-hidden-check outcome vector, and the winner this module returns is *always* re-executed
by the caller before it counts (produce_best_of_n / loop.py's normal materialize -> verify path).

Why the HIDDEN sub-signature specifically? The coder can (indirectly) shape a patch around the
visible checks it is graded on, so agreement on VISIBLE outcomes is cheap and gameable. The hidden
checks are never serialized into the coder prompt (see forgeloop/verifiers/hidden.py); agreement on
their executed outcomes is therefore a signal the policy could not have fabricated. A lone candidate
that satisfies every visible check but trips a hidden one is overfit — it lands in its own singleton
hidden-signature group and is out-voted by the consensus set that actually passes the held-out checks.

Fallback contract (never fakes green): if the task declares NO hidden checks, or if NOT ONE candidate
passes every hidden check, there is no held-out consensus to trust and this returns winner_index=-1.
The caller then falls back to best_of_n_execution (reward-ranked real execution) — exactly like the
signature selector's fallback. This module orchestrates ONLY real execution; it decides nothing itself.

Pure orchestration at module load — imports NOTHING heavy (no torch/numpy). Safe to import at the top
of loop.py / select.py alongside best_of_n_execution.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import PatchParseError, parse_files_response
from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.training.reward import RewardWeights
from forgeloop.verifiers import hidden as hidden_mod
from forgeloop.verifiers.command_verifier import run_verifier


def _hidden_signature(candidate_text: str, task, sandbox) -> Optional[tuple]:
    """Materialize one candidate in a clean sandbox, run the REAL verifier, and return its frozen
    HIDDEN sub-signature: ``tuple(sorted((command, passed)))`` over the held-out checks only.

    Returns None when the candidate cannot contribute a hidden signature at all — it did not parse,
    escaped its allowed paths, produced no diff, or the task ran no hidden checks. A None-signature
    candidate can never join a consensus group (it corroborates nothing), so it is never chosen; the
    reason it failed is caught downstream by the real verifier regardless.

    Every value here is EXECUTED. No model, no heuristic — the exact CheckResults the judge produces.
    """
    try:
        files, _notes = parse_files_response(candidate_text)
    except PatchParseError:
        return None

    sandbox.reset()
    try:
        materialize_files(Path(sandbox.workspace), files,
                          task.allowed_paths, task.forbidden_paths)
    except PathViolation:
        return None
    if not sandbox.patch().strip():
        return None  # no change -> nothing executed on the patch's behalf

    checks, _passed = run_verifier(sandbox, task)
    _setup, _visible, hidden = hidden_mod.partition_checks(checks)
    if not hidden:
        return None  # no held-out checks ran for this candidate -> no hidden consensus signal
    return tuple(sorted((str(c.command), bool(c.passed)) for c in hidden))


def _n_hidden_passed(signature: tuple) -> int:
    """How many held-out checks this hidden signature passes. ``signature`` is the frozen tuple of
    (command, passed) pairs returned by _hidden_signature; count the True outcomes."""
    return sum(1 for _cmd, ok in signature if ok)


def _all_hidden_passed(signature: tuple) -> bool:
    """True iff the signature is a real, non-empty hidden vector with EVERY held-out check passing.
    Only such signatures are eligible to win — a consensus set that agrees on FAILING a hidden check
    is agreement on being wrong, and must never be selected (that would reward corroborated overfit)."""
    return len(signature) > 0 and all(ok for _cmd, ok in signature)


def best_of_n_consensus(task, sandbox, candidates: list[str],
                        weights: Optional[RewardWeights] = None,
                        log=None) -> tuple[int, dict]:
    """CodeT consensus over the HELD-OUT check signature. Returns ``(winner_index, report)``.

    Algorithm (all real execution):
      1. For every candidate, materialize it in a clean sandbox and run the REAL verifier; freeze its
         HIDDEN sub-signature = tuple(sorted((command, passed))) over the held-out checks.
      2. Group candidates by that hidden signature. Candidates in the same group AGREE on every
         held-out outcome — they corroborate each other (CodeT dual-execution agreement).
      3. Among groups whose signature passes EVERY hidden check, score each ``|group| * (#hidden
         passed)`` and take the top group; ties break toward the group with the lowest-index member
         (deterministic). Return that group's LOWEST-index member as the winner.
      4. If the task has NO hidden checks, or NOT ONE candidate passes every hidden check, return
         winner_index = -1 so the caller falls back to best_of_n_execution (never fakes green).

    The sandbox is reset to base before returning (each candidate mutated it). ``weights`` is accepted
    for signature/interface parity with best_of_n_execution / best_of_n_signature; the hidden
    consensus is over raw executed outcomes and does not depend on reward weights. The winner is
    RE-EXECUTED by the caller before it counts — consensus only RANKS.
    """
    signatures: list[Optional[tuple]] = [
        _hidden_signature(text, task, sandbox) for text in candidates
    ]

    # Group candidate indices by their frozen hidden signature (skip None — no signal to corroborate).
    groups: dict[tuple, list[int]] = {}
    for i, sig in enumerate(signatures):
        if sig is None:
            continue
        groups.setdefault(sig, []).append(i)

    # Eligible groups are those whose hidden signature passes EVERY held-out check.
    passing = {sig: idxs for sig, idxs in groups.items() if _all_hidden_passed(sig)}

    winner = -1
    winner_score = 0
    if passing:
        # CodeT score: |group| * (# hidden checks the group agrees on passing). For a fully-passing
        # signature that is |group| * len(signature). Tie-break: prefer the group with the lowest
        # member index so the result is deterministic and stable.
        def _score(sig: tuple) -> tuple:
            idxs = passing[sig]
            return (len(idxs) * _n_hidden_passed(sig), -min(idxs))

        best_sig = max(passing, key=_score)
        winner = min(passing[best_sig])
        winner_score = len(passing[best_sig]) * _n_hidden_passed(best_sig)

    sandbox.reset()  # leave the workspace at base for the caller's own materialize / re-execution

    report = {
        "n_candidates": len(candidates),
        "n_hidden_checks": len(signatures[0]) if signatures and signatures[0] is not None
                           else max((len(s) for s in signatures if s is not None), default=0),
        "n_groups": len(groups),
        "groups": [
            {
                "size": len(idxs),
                "indices": idxs,
                "n_hidden_passed": _n_hidden_passed(sig),
                "all_hidden_passed": _all_hidden_passed(sig),
                "score": len(idxs) * _n_hidden_passed(sig),
            }
            for sig, idxs in groups.items()
        ],
        "n_no_signature": sum(1 for s in signatures if s is None),
        "winner_index": winner,
        "winner_score": winner_score,
    }
    if log:
        if winner < 0:
            log(f"  best-of-n[consensus]: no hidden-passing consensus set "
                f"({report['n_no_signature']} no-signature / {len(candidates)}) -> fallback")
        else:
            log(f"  best-of-n[consensus]: winner={winner} from top set "
                f"(score={winner_score}, {report['n_groups']} group(s))")
    return winner, report
