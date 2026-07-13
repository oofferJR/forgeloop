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


def test_testdiff_fold_is_bounded_anchored_and_off_by_default():
    """Batch-10 wiring: the MiMo test-difficulty-tiered credit folds into score_completion ONLY when
    weights.testdiff AND tiers are supplied AND the patch is NOT all-pass; contribution equals the
    passed checks' tier weights * testdiff_cap, a cold-start {} map adds exactly 0.0, and with the
    flag off (or tiers None) the total is byte-identical to today. Grounded: the tiers weight the
    EXECUTED per_check vector of a real verifier run over the sample repo."""
    from forgeloop.training.reward import score_completion

    w_off = RewardWeights()
    assert w_off.testdiff is False, "testdiff must be OFF by default"
    assert w_off.testdiff_cap < w_off.all_pass, "testdiff_cap must sit strictly below all_pass"
    assert w_off.testdiff_cap == w_off.dense_cap == 1.8, "cap mirrors dense_cap (0.9*per_check)"

    # Two checks so a wrong patch is a PARTIAL pass: `python parser.py` executes the module (green
    # even for the wrong patch — it's valid python), `python test_parser.py` grades behavior (red).
    c_easy, c_hard = "python parser.py", "python test_parser.py"
    task = Task(
        task_id="reward-testdiff-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=[c_easy, c_hard]),
        sandbox="local",
    )
    tiers = {c_easy: 0.25, c_hard: 0.75}  # a build_tiers-shaped one-task map (weights sum to 1.0)
    with tempfile.TemporaryDirectory() as td:
        tr = TaskReward(task, Path(td))
        try:
            base = tr.score(_WRONG)  # default weights: testdiff off
            w_on = RewardWeights(testdiff=True)
            on = score_completion(task, _WRONG, tr.sandbox, w_on, testdiff_tiers=tiers)
            cold = score_completion(task, _WRONG, tr.sandbox, w_on, testdiff_tiers={})
            no_tiers = score_completion(task, _WRONG, tr.sandbox, w_on)  # tiers None -> untouched
            correct_on = score_completion(task, _CORRECT, tr.sandbox, w_on, testdiff_tiers=tiers)
        finally:
            tr.close()

    assert not base.passed and base.per_check == [(c_easy, True), (c_hard, False)], base.per_check
    expected = 0.25 * w_on.testdiff_cap  # only the easy check passed
    assert abs(on.components["testdiff"] - expected) < 1e-9, on.components
    assert abs(on.total - (base.total + expected)) < 1e-9, (on.total, base.total)
    # cold start ({} map) contributes exactly 0.0; tiers=None never enters the block at all.
    assert cold.components.get("testdiff") == 0.0 and abs(cold.total - base.total) < 1e-9
    assert "testdiff" not in no_tiers.components and abs(no_tiers.total - base.total) < 1e-9
    # ANCHOR: the boosted partial pass still sits below the all-pass bonus alone, and an all-pass
    # patch is returned unchanged by the fold (no testdiff component).
    assert on.total < w_on.all_pass, (on.total, w_on.all_pass)
    assert correct_on.passed and "testdiff" not in correct_on.components
    assert correct_on.total > on.total, (correct_on.total, on.total)
    print(f"PASS test_testdiff_fold_is_bounded_anchored_and_off_by_default "
          f"(base={base.total}, on={on.total}, correct={correct_on.total})")


def test_shaping_caps_joint_anchor_guard():
    """REGRESSION (Batch-10 review): each shaping combiner clamps only its OWN term, so
    individually-legal caps could SUM past the all_pass anchor (e.g. testdiff_cap=9.0 + dense 1.8
    + stage 1.8 = 12.6 > 10.0 — a coverage-withheld fake-green patch would then outrank an honest
    all-pass patch). score_completion must fail fast on such a config; the shipped defaults (and
    the all-off default path) stay silent. Pure — the guard fires before any sandbox work, so no
    task/sandbox is needed."""
    from forgeloop.training.reward import score_completion

    # Jointly-broken caps -> loud ValueError BEFORE anything executes (task/sandbox never touched).
    bad = RewardWeights(dense=True, stage_credit=True, testdiff=True, testdiff_cap=9.0)
    try:
        score_completion(None, "", None, bad)
        raise AssertionError("jointly anchor-breaking shaping caps did not raise")
    except ValueError as exc:
        msg = str(exc)
        assert "all_pass" in msg and "testdiff_cap" in msg, msg

    # A single oversized cap is re-clamped per-term by its combiner (9.0 < 10.0 effective) — legal.
    solo = RewardWeights(testdiff=True, testdiff_cap=9.0)
    res = score_completion(None, "", None, solo)  # "" has no parseable patch -> parse_fail result
    assert res.total == solo.parse_fail, res

    # All three shaping terms ON at the SHIPPED default caps (1.8*3 = 5.4 < 10.0) -> silent.
    ok = RewardWeights(dense=True, stage_credit=True, testdiff=True)
    res_ok = score_completion(None, "", None, ok)
    assert res_ok.total == ok.parse_fail, res_ok

    # Default weights (all shaping off) -> guard is a strict no-op.
    res_def = score_completion(None, "", None, RewardWeights())
    assert res_def.total == RewardWeights().parse_fail, res_def
    print("PASS test_shaping_caps_joint_anchor_guard")


def main() -> int:
    test_reward_is_grounded_in_the_verifier()
    test_testdiff_fold_is_bounded_anchored_and_off_by_default()
    test_shaping_caps_joint_anchor_guard()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
