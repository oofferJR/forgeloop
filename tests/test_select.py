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


def main() -> int:
    test_best_of_n_execution_picks_the_passing_candidate()
    test_produce_best_of_n_returns_passing_output()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
