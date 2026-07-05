"""Offline tests for best-of-N selection — execution path only (no torch, no network).

Mirrors tests/test_reward.py: a real Task over examples/sample_repo_python with a real verifier
check. We prove (1) best_of_n_execution picks the candidate that actually passes the verifier over a
wrong one, and (2) produce_best_of_n (the loop entry point) with a CoderAgent over a scripted fake
provider returns a CoderOutput whose files apply and pass. The trained-ORM path is exercised only by
its lazy import boundary (it needs torch + a trained adapter, so it's out of scope offline).

Runnable as `python tests/test_select.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.agents.coder import CoderAgent  # noqa: E402
from forgeloop.agents.context import build_context  # noqa: E402
from forgeloop.providers.base import LLMResponse  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.reward import TaskReward  # noqa: E402
from forgeloop.training.select import best_of_n_execution, produce_best_of_n  # noqa: E402

SEED = ROOT / "examples" / "sample_repo_python"

_CORRECT = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n    return int(text.split(\",\")[0])\n"}})
_WRONG = json.dumps({"files": {"parser.py": "def parse(text):\n    return None\n"}})

# A SECOND passing candidate with a DELIBERATELY LOWER real total: same behavior as _CORRECT (so it
# passes every check) but padded past minimal_diff_max_lines (25) so the +2.0 minimal_diff bonus is
# withheld. Its real total is therefore 12.0 (per_check 2.0 + all_pass 10.0) vs _CORRECT's 14.0
# (+minimal_diff 2.0). Used to prove the cache preserves the REAL total that decides selection.
_CORRECT_BLOATED = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n"
    + "".join(f"    # pad line {i} (behavior-neutral, inflates churn past minimal_diff)\n"
             for i in range(30))
    + "    return int(text.split(\",\")[0])\n"}})


def _task() -> Task:
    return Task(
        task_id="select-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        sandbox="local",
    )


class _FakeProvider:
    """Returns a scripted list of completions, cycling. Has a .model attr like a real provider."""

    def __init__(self, scripted: list[str]):
        self.model = "fake-coder"
        self._scripted = scripted
        self._i = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        text = self._scripted[self._i % len(self._scripted)]
        self._i += 1
        return LLMResponse(text=text, model=self.model, cost_usd=0.01)


def test_best_of_n_execution_picks_the_passing_candidate():
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            candidates = [_WRONG, _CORRECT]  # correct is index 1
            best_index, best_result, results = best_of_n_execution(
                tr.task, tr.sandbox, candidates)

            assert best_index == 1, best_index
            assert best_result.passed is True, best_result
            # correct (index 1) beats wrong (index 0) on total reward
            assert results[1].total > results[0].total, (results[1].total, results[0].total)
            assert not results[0].passed, results[0]
        finally:
            tr.close()
    print("PASS test_best_of_n_execution_picks_the_passing_candidate")


def test_produce_best_of_n_returns_passing_output():
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            context = build_context(tr.sandbox, tr.task)
            # scripted: a wrong sample then a correct one -> best-of-2 must surface the correct one
            provider = _FakeProvider([_WRONG, _CORRECT])
            coder = CoderAgent(provider)

            out = produce_best_of_n(coder, tr.task, context, [], tr.sandbox, n=2,
                                    verifier_adapter=None)

            # the winner's files apply cleanly and pass the real verifier
            assert "parser.py" in out.files, out.files
            assert "if not text" in out.files["parser.py"], out.files["parser.py"]
            # cost summed across the 2 sampled responses
            assert abs(out.response.cost_usd - 0.02) < 1e-9, out.response.cost_usd
            assert out.response.model == "fake-coder", out.response.model

            # prove it actually passes: score the winner against the verifier
            result = tr.score(out.response.text)
            assert result.passed is True, result
        finally:
            tr.close()
    print("PASS test_produce_best_of_n_returns_passing_output")


def test_cache_hit_total_equals_miss_total():
    """REGRESSION (Batch-7 flagship): a cache HIT must replay the SAME real total as its own miss.

    The bug: best_of_n_execution's hit branch reconstructed RewardResult.total as all_pass-or-0.0,
    dropping per_check partial credit / minimal_diff / test_deletion / dense. So the SAME passing
    candidate scored 14.0 on the first (miss) call but 10.0 on a subsequent (hit) call — a hit that
    'replays a real verdict' actually fabricated a WRONG (lossy) total. We run best_of_n_execution
    TWICE with a SHARED VerifyCache on the same passing candidate and assert the totals match exactly
    (and both passed). Pre-fix this asserted 14.0 == 10.0 and FAILED.
    """
    from forgeloop.verifiers.verify_cache import VerifyCache

    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            cache = VerifyCache()
            # Run #1: MISS — executes for real, stores the full verdict (incl. total) in the cache.
            _bi1, _br1, results1 = best_of_n_execution(tr.task, tr.sandbox, [_CORRECT], cache=cache)
            # Run #2: HIT — byte-identical candidate, served from the shared cache without re-running.
            _bi2, _br2, results2 = best_of_n_execution(tr.task, tr.sandbox, [_CORRECT], cache=cache)

            assert results1[0].passed and results2[0].passed, (results1[0], results2[0])
            # The headline invariant: hit total == miss total (both the full 14.0, not a lossy 10.0).
            assert results1[0].total == results2[0].total, (
                f"cache hit fabricated a different total than its miss: "
                f"miss={results1[0].total} hit={results2[0].total}")
            # And it must be the FULL reward (per_check + all_pass + minimal_diff = 14.0), proving the
            # hit did not silently collapse to all_pass=10.0.
            assert results2[0].total == 14.0, (
                f"expected the full replayed total 14.0, got {results2[0].total}")
            # Prove run #2 was truly a hit (nothing new executed => still one cache entry, one hit).
            assert cache.stats()["hits"] == 1 and cache.stats()["entries"] == 1, cache.stats()
        finally:
            tr.close()
    print("PASS test_cache_hit_total_equals_miss_total")


def test_cache_sharing_selects_higher_real_total_regardless_of_hit():
    """REGRESSION (Batch-7 flagship): across cache-sharing calls, selection must follow the REAL
    total — a cached passing candidate must NOT lose to a freshly-executed passing peer it out-scores.

    _CORRECT (tight, real total 14.0) and _CORRECT_BLOATED (padded, real total 12.0) BOTH pass every
    check. We seed the cache with _CORRECT via a first call (so it becomes a HIT), then run a second
    call over [_CORRECT_BLOATED (miss, 12.0), _CORRECT (hit)] sharing the same cache. The winner must
    be _CORRECT — index 1 — because its REAL total 14.0 > 12.0. Pre-fix the _CORRECT hit reconstructed
    to 10.0 < 12.0, so the bloated peer wrongly won: the cache changed the selection winner.
    """
    from forgeloop.verifiers.verify_cache import VerifyCache

    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td))
        try:
            cache = VerifyCache()
            # First call: execute _CORRECT alone so its full verdict (total 14.0) is memoized.
            best_of_n_execution(tr.task, tr.sandbox, [_CORRECT], cache=cache)
            assert cache.stats()["entries"] == 1, cache.stats()

            # Second call, SHARED cache: bloated peer is a fresh MISS (12.0); _CORRECT is a HIT (14.0).
            candidates = [_CORRECT_BLOATED, _CORRECT]  # _CORRECT is index 1
            best_index, best_result, results = best_of_n_execution(
                tr.task, tr.sandbox, candidates, cache=cache)

            # Both candidates genuinely pass; they differ only in real total.
            assert results[0].passed and results[1].passed, results
            assert results[0].total == 12.0, results[0].total  # bloated (miss): no minimal_diff
            assert results[1].total == 14.0, results[1].total  # tight   (hit):  full reward replayed
            # The higher-REAL-total passing candidate wins, even though it came from the cache.
            assert best_index == 1, (
                f"cache-served _CORRECT (14.0) must beat freshly-run bloated peer (12.0); "
                f"got winner index {best_index} with total {best_result.total}")
            assert best_result.total == 14.0, best_result.total
            # Confirm the mixed hit/miss actually happened (one prior hit-less entry, now +1 miss +1 hit).
            assert cache.stats()["hits"] == 1, cache.stats()
            assert cache.stats()["entries"] == 2, cache.stats()  # +1 for the bloated peer
        finally:
            tr.close()
    print("PASS test_cache_sharing_selects_higher_real_total_regardless_of_hit")


def main() -> int:
    test_best_of_n_execution_picks_the_passing_candidate()
    test_produce_best_of_n_returns_passing_output()
    test_cache_hit_total_equals_miss_total()
    test_cache_sharing_selects_higher_real_total_regardless_of_hit()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
