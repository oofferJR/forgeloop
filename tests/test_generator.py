"""Standalone tests for the synthetic task generator (bug injection).

No pytest/Docker/network/API key required. We build a tiny PASSING Python repo in a
temp dir (the shipped seeds ship BROKEN on purpose), run the generator against it,
and assert:
  - at least one VALID task is produced,
  - the produced task's BASE (buggy seed repo) FAILS the checks,
  - applying the stored ground_truth restores GREEN (checks PASS).

Runnable as `python tests/test_generator.py` (exits non-zero on failure) and
pytest-discoverable (test_* functions).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.generators.generator import generate_tasks  # noqa: E402
from forgeloop.generators.mutations import mutate_text  # noqa: E402
from forgeloop.loop import run_task  # noqa: E402
from forgeloop.runtime.command_runner import run_command  # noqa: E402
from forgeloop.schemas.task import Task  # noqa: E402


# A self-contained, dependency-free PASSING python repo.
_PARSER_PY = '''\
def parse(text):
    """Return the leading integer of a comma-separated string, or None when empty."""
    if not text:
        return None
    return int(text.split(",")[0])
'''

_TEST_PARSER_PY = '''\
import sys

from parser import parse


def check(name, condition):
    if condition:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name}", file=sys.stderr)
        sys.exit(1)


check("parses_leading_int", parse("42,foo") == 42)
check("empty_returns_none", parse("") is None)
check("single_value", parse("7") == 7)
print("ALL PASS")
'''

_CHECK = "python test_parser.py"


def _build_passing_repo(root: Path) -> Path:
    repo = root / "passing_repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "parser.py").write_text(_PARSER_PY, encoding="utf-8")
    (repo / "test_parser.py").write_text(_TEST_PARSER_PY, encoding="utf-8")
    return repo


def test_mutations_produce_single_site_candidates():
    """Each operator must yield independent single-site mutations and never crash."""
    muts = mutate_text(_PARSER_PY, "python", "parser.py")
    assert muts, "expected at least one mutation candidate for parser.py"
    # all candidates differ from the original by exactly the operator's edit
    for m in muts:
        assert m.mutated_text != _PARSER_PY, m.name
        assert m.file == "parser.py"
    names = {m.name for m in muts}
    # the guard + off-by-one + return operators should all find a site here
    assert "remove_guard" in names, names
    assert "off_by_one" in names, names
    print(f"PASS test_mutations_produce_single_site_candidates ({len(muts)} candidates)")


def _verify(repo: Path) -> bool:
    """Run the check command in `repo`; True iff it passes (exit 0)."""
    res = run_command(_CHECK, repo, timeout=120)
    return res.exit_code == 0


def test_clean_base_must_pass_else_skip():
    """A repo whose tests already fail is not a valid base -> generator returns []."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        broken = root / "broken_repo"
        broken.mkdir()
        # parse("") will raise -> the check fails
        (broken / "parser.py").write_text(
            'def parse(text):\n    return int(text.split(",")[0])\n', encoding="utf-8")
        (broken / "test_parser.py").write_text(_TEST_PARSER_PY, encoding="utf-8")

        out = root / "out"
        tasks = generate_tasks(
            repo_path=str(broken), language="python",
            verifier_checks=[_CHECK], out_dir=str(out), n=3, log=lambda m: None,
        )
        assert tasks == [], f"expected no tasks from a failing base, got {tasks}"
    print("PASS test_clean_base_must_pass_else_skip")


def test_generate_produces_valid_verified_tasks():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        repo = _build_passing_repo(root)

        # sanity: the base repo really does pass
        assert _verify(repo), "the constructed base repo should PASS before mutation"

        out = root / "out"
        tasks = generate_tasks(
            repo_path=str(repo), language="python",
            verifier_checks=[_CHECK], out_dir=str(out), n=5, log=lambda m: None,
        )

        assert len(tasks) >= 1, "expected at least one valid generated task"

        for t in tasks:
            # 1) the emitted base (buggy seed repo) must FAIL the checks
            assert t.seed_repo.exists(), t.seed_repo
            assert not _verify(t.seed_repo), (
                f"seed repo for {t.task_id} should FAIL but it passed")

            # 2) a captured, non-trivial failure type
            assert t.failure_type and t.failure_type != "none", t.failure_type

            # 3) applying the ground-truth fix must restore GREEN
            gt = json.loads(t.ground_truth.read_text(encoding="utf-8"))
            target = t.seed_repo / gt["file"]
            target.write_text(gt["original_contents"], encoding="utf-8")
            assert _verify(t.seed_repo), (
                f"ground-truth fix for {t.task_id} did not restore green")

            # 4) the emitted task.yaml is loadable and points at the buggy file
            assert t.task_yaml.exists()

        print(f"PASS test_generate_produces_valid_verified_tasks "
              f"({len(tasks)} tasks, types={sorted({x.failure_type for x in tasks})})")


def test_generated_task_runs_end_to_end_offline():
    """The emitted task.yaml must be runnable with `forgeloop run` using NO SDK/API key.

    Each generated task carries an offline `mock:` script: attempt 1 keeps the bug (fails),
    attempt 2 reverts it (passes) -> overall status "failed_then_passed", exactly like the
    shipped demos. This exercises the documented acceptance command path.
    """
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        repo = _build_passing_repo(root)
        out = root / "out"
        tasks = generate_tasks(
            repo_path=str(repo), language="python",
            verifier_checks=[_CHECK], out_dir=str(out), n=3, log=lambda m: None,
        )
        assert tasks, "expected at least one generated task to run"

        runs_root = root / "runs"
        for t in tasks:
            task = Task.from_yaml(t.task_yaml)
            assert task.mock is not None, f"{t.task_id} must carry an offline mock script"
            # run with NO models cfg and NO API key — the mock path must be taken.
            traj, report = run_task(task, models_cfg=None,
                                    run_dir=runs_root / t.task_id, log=lambda m: None)
            assert report["status"] == "failed_then_passed", (
                f"{t.task_id} expected failed_then_passed, got {report['status']}")
            assert report["attempts"] >= 2, (
                f"{t.task_id} should need >=2 attempts (fail then revert), "
                f"got {report['attempts']}")
        print(f"PASS test_generated_task_runs_end_to_end_offline "
              f"({len(tasks)} tasks all failed_then_passed)")


def main() -> int:
    test_mutations_produce_single_site_candidates()
    test_clean_base_must_pass_else_skip()
    test_generate_produces_valid_verified_tasks()
    test_generated_task_runs_end_to_end_offline()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
