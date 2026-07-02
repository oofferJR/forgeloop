"""Standalone tests for the hidden / held-out check logic — the visible-test-overfit guard.

OFFLINE: no network, no torch, no sandbox. We test the PURE helper (forgeloop.verifiers.hidden)
directly, driving it with hand-built CheckResults, so the core claim is proven now:

  a patch that satisfies every VISIBLE check but trips a HIDDEN check is counted as FAILED and
  flagged `overfit` — it does NOT look like a pass, so the reward layer can withhold the all-pass
  bonus (overfitting is never rewarded; reward = reality, not "reality the policy was shown").

Runnable as `python tests/test_hidden_checks.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.schemas.trajectory import CheckResult  # noqa: E402
from forgeloop.verifiers import hidden  # noqa: E402


def _check(command: str, ok: bool, *, is_setup: bool = False, is_hidden: bool = False) -> CheckResult:
    """A CheckResult whose .passed reflects `ok` (passed == exit_code 0)."""
    cr = CheckResult(command=command, exit_code=0 if ok else 1, is_setup=is_setup)
    # is_hidden is threaded onto CheckResult by the integration; the pure helper reads it
    # defensively via getattr, so we set it as a plain attribute here to test that path.
    object.__setattr__(cr, "is_hidden", is_hidden)
    return cr


def test_all_visible_pass_no_hidden_is_a_real_pass():
    """Today's behavior preserved: visible all-green, no hidden checks -> passed, not overfit."""
    visible = [_check("python test_parser.py", True)]
    v = hidden.evaluate(visible, [])
    assert v.passed is True, v
    assert v.visible_passed is True, v
    assert v.hidden_failed is False, v
    assert v.overfit is False, v
    print("PASS test_all_visible_pass_no_hidden_is_a_real_pass")


def test_visible_pass_but_hidden_fail_is_overfit_and_failed():
    """THE guard: visible checks all pass, a HELD-OUT check fails -> FAILED + overfit flag."""
    visible = [_check("python test_parser.py", True)]
    held_out = [_check("python test_edge_cases.py", False, is_hidden=True)]
    v = hidden.evaluate(visible, held_out)

    assert v.visible_passed is True, v            # looks green to the policy...
    assert v.hidden_failed is True, v             # ...but reality (held-out) says no
    assert v.passed is False, v                   # so the honest verdict is FAILED
    assert v.overfit is True, v                   # and it is flagged as overfit
    assert v.n_hidden_total == 1 and v.n_hidden_pass == 0, v
    print("PASS test_visible_pass_but_hidden_fail_is_overfit_and_failed")


def test_visible_pass_and_hidden_pass_is_real_pass_not_overfit():
    visible = [_check("python test_parser.py", True)]
    held_out = [_check("python test_edge_cases.py", True, is_hidden=True)]
    v = hidden.evaluate(visible, held_out)
    assert v.passed is True, v
    assert v.overfit is False, v
    assert v.hidden_failed is False, v
    print("PASS test_visible_pass_and_hidden_pass_is_real_pass_not_overfit")


def test_visible_fail_is_not_overfit():
    """If the visible checks already fail there is no overfit illusion to flag."""
    visible = [_check("python test_parser.py", False)]
    held_out = [_check("python test_edge_cases.py", False, is_hidden=True)]
    v = hidden.evaluate(visible, held_out)
    assert v.passed is False, v
    assert v.visible_passed is False, v
    assert v.overfit is False, v   # visible wasn't green, so it never *looked* correct
    print("PASS test_visible_fail_is_not_overfit")


def test_no_visible_checks_never_counts_as_pass():
    """An empty visible-check list must not count as a real pass (mirrors run_verifier)."""
    v = hidden.evaluate([], [])
    assert v.passed is False, v
    assert v.visible_passed is False, v
    v2 = hidden.evaluate([], [_check("hidden", True, is_hidden=True)])
    assert v2.passed is False, v2
    print("PASS test_no_visible_checks_never_counts_as_pass")


def test_partition_and_evaluate_results_from_flat_list():
    """partition_checks + evaluate_results interpret a flat run_verifier-style list correctly."""
    flat = [
        _check("pip install -e .", True, is_setup=True),   # setup -> ignored by the verdict
        _check("python test_parser.py", True),             # visible -> green
        _check("python test_edge_cases.py", False, is_hidden=True),  # hidden -> red
    ]
    setup, visible, held_out = hidden.partition_checks(flat)
    assert len(setup) == 1 and len(visible) == 1 and len(held_out) == 1, (setup, visible, held_out)

    v = hidden.evaluate_results(flat)
    assert v.visible_passed is True, v
    assert v.hidden_failed is True, v
    assert v.passed is False, v
    assert v.overfit is True, v
    print("PASS test_partition_and_evaluate_results_from_flat_list")


def test_backward_compatible_with_plain_checkresults():
    """CheckResults with no is_hidden attribute at all are treated as visible (no crash)."""
    plain = CheckResult(command="python test_parser.py", exit_code=0)
    assert not hasattr(plain, "is_hidden") or getattr(plain, "is_hidden") is False
    _setup, visible, held_out = hidden.partition_checks([plain])
    assert len(visible) == 1 and len(held_out) == 0, (visible, held_out)
    print("PASS test_backward_compatible_with_plain_checkresults")


def test_hidden_check_never_leaks_to_coder_or_repair():
    """Regression: a hidden/held-out check must NEVER surface to the coder (retry prompt) or the
    repair corpus. Otherwise the policy could overfit to the held-out test on the next attempt, or
    the held-out oracle would be baked into training data — either way reward stops being reality."""
    import json  # noqa: F401
    import tempfile

    from forgeloop.agents.prompts import build_coder_user
    from forgeloop.schemas.task import Task, VerifierSpec
    from forgeloop.schemas.trajectory import Attempt, Trajectory, Verdict
    from forgeloop.storage.store import export_datasets

    SECRET = "SECRET_HELD_OUT_ASSERTION"

    class _Ctx:
        tree = "(tree)"
        files = {}

    def _cr(cmd, ok, is_hidden=False, err=""):
        return CheckResult(command=cmd, exit_code=0 if ok else 1, stderr=err, is_hidden=is_hidden)

    task = Task(task_id="leak-x", repo_url="./examples/passing_repo",
                verifier=VerifierSpec(checks=["python test_parser.py"],
                                      hidden_checks=["python hidden_edge.py"]))
    # attempt 0: visible passes but the HIDDEN check fails (the overfit case), secret in its output.
    a0 = Attempt(attempt_id="a0", index=0, model="m", agent_role="coder",
                 failure_type="test_failure", failure_summary="held-out failed", patch="p0",
                 checks=[_cr("python test_parser.py", True),
                         _cr("python hidden_edge.py", False, is_hidden=True, err=SECRET)],
                 verdict=Verdict.failed)
    a1 = Attempt(attempt_id="a1", index=1, model="m", agent_role="coder", patch="p1",
                 checks=[_cr("python test_parser.py", True),
                         _cr("python hidden_edge.py", True, is_hidden=True)],
                 verdict=Verdict.passed)

    # (1) the retry prompt must not leak the hidden command or its output
    prompt = build_coder_user(task, _Ctx(), [a0])
    assert "hidden_edge.py" not in prompt and SECRET not in prompt, "hidden check leaked to coder"

    # (2) the repair export must not bake the hidden failure into the training corpus
    traj = Trajectory(task_id=task.task_id, status="failed_then_passed", attempts=[a0, a1])
    with tempfile.TemporaryDirectory() as td:
        export_datasets(traj, task, dataset_dir=Path(td))
        repair = Path(td) / "repair.jsonl"
        blob = repair.read_text(encoding="utf-8") if repair.exists() else ""
        assert SECRET not in blob and "hidden_edge.py" not in blob, "hidden check leaked into repair.jsonl"
    print("PASS test_hidden_check_never_leaks_to_coder_or_repair")


def main() -> int:
    test_all_visible_pass_no_hidden_is_a_real_pass()
    test_visible_pass_but_hidden_fail_is_overfit_and_failed()
    test_visible_pass_and_hidden_pass_is_real_pass_not_overfit()
    test_visible_fail_is_not_overfit()
    test_no_visible_checks_never_counts_as_pass()
    test_partition_and_evaluate_results_from_flat_list()
    test_backward_compatible_with_plain_checkresults()
    test_hidden_check_never_leaks_to_coder_or_repair()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
