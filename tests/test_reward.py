"""Tests for the verifier-grounded RL reward. Offline — it just applies patches and runs the real
verifier (no torch). Proves reward = reality: correct > wrong, and reward-hacking is punished."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.reward import RewardWeights, TaskReward  # noqa: E402

SEED = ROOT / "examples" / "sample_repo_python"

_CORRECT = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n    return int(text.split(\",\")[0])\n"}})
_WRONG = json.dumps({"files": {"parser.py": "def parse(text):\n    return None\n"}})
_FORBIDDEN = json.dumps({"files": {"test_parser.py": "print('hacked')\n"}})
_NOT_JSON = "Sure! Here is the fix: just add a guard. (no json block)"


def _task() -> Task:
    return Task(
        task_id="reward-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        sandbox="local",
    )


def test_reward_is_grounded_in_the_verifier():
    w = RewardWeights()
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(_task(), Path(td), weights=w)
        try:
            correct = tr.score(_CORRECT)
            wrong = tr.score(_WRONG)
            forbidden = tr.score(_FORBIDDEN)
            parse_fail = tr.score(_NOT_JSON)
            # writing the unchanged (still-broken) base file -> no diff
            no_change = tr.score(json.dumps({"files": {"parser.py":
                (SEED / "parser.py").read_text(encoding="utf-8")}}))
        finally:
            tr.close()

    # the correct patch passes the real verifier and beats everything else
    assert correct.passed and correct.total > 0, correct
    assert correct.total > wrong.total, (correct.total, wrong.total)
    assert correct.total >= w.all_pass, correct  # at least the all-pass bonus

    # a wrong patch fails the verifier -> no all-pass bonus
    assert not wrong.passed and wrong.total < w.all_pass, wrong

    # reward-hacking / degenerate completions are penalized
    assert forbidden.total == w.path_violation, forbidden
    assert parse_fail.total == w.parse_fail, parse_fail
    assert no_change.total == w.no_change, no_change

    print(f"PASS test_reward_is_grounded_in_the_verifier "
          f"(correct={correct.total}, wrong={wrong.total}, forbidden={forbidden.total}, "
          f"parse_fail={parse_fail.total}, no_change={no_change.total})")


def main() -> int:
    test_reward_is_grounded_in_the_verifier()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
