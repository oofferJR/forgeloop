"""Standalone, OFFLINE tests for the TEST-GENERATION task family (forgeloop.generators.testgen).

**reward = reality.** A ``test_gen`` task asks the agent to WRITE a test suite for a GREEN reference, and
the JUDGE is pure execution — no model scores anything:
  * the written suite MUST PASS against the reference (a test that fails correct code is invalid -> 0), and
  * its value is how many real MUTANTS of the reference it KILLS (the mutation-adequacy reward in [0,1]).

These tests run OFFLINE on ``examples/passing_repo`` (base is GREEN under ``python test_parser.py``) over a
throwaway LocalSandbox. No models, no torch, no network. The reference ``parse(text)`` returns the leading
comma-separated integer (or None when empty), and the generator finds 4 verified surviving mutants:
  1. off_by_one       -> ``split(",")[1]``  (breaks parse("42,foo") / parse("7"))
  2. remove_guard      -> drops the empty guard (breaks parse("") -> ValueError)
  3. replace_return    -> always ``return None`` (breaks every non-empty input)
  4. negate_condition  -> ``if text:`` (returns None for non-empty input)

We prove:
  * make_testgen_task emits a valid test_gen Task: task_type=test_gen, allowed_paths = the ONE test file
    the agent writes, forbidden_paths = the source under test, a seed repo + a mutants manifest.
  * score_testgen gives a STRONG suite (passes reference + kills all mutants) kill_rate 1.0; an INVALID
    suite (fails the reference) exactly 0.0; a WEAK-but-valid suite (passes reference, kills few) an
    intermediate score strictly between 0 and the strong suite's.
  * subprocess PURITY: importing the module drags in no torch/numpy.

Runnable as ``python tests/test_testgen.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.testgen import (  # noqa: E402
    make_testgen_task,
    score_testgen,
)
# Alias on import: the public name `testgen_dry_run` starts with "test", so importing it into this
# module's namespace under its own name would make pytest COLLECT it as a test function (and fail on a
# missing `repo_path` fixture). Aliasing to a non-"test" name keeps it callable without being collected.
from forgeloop.generators.testgen import testgen_dry_run as run_testgen_dry_run  # noqa: E402
from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Task, TaskType  # noqa: E402

_PASSING_REPO = (ROOT / "examples" / "passing_repo").as_posix()
_CHECK = "python test_parser.py"


# The suites the agent might write into the allowed test file (test_generated.py, colocated with
# parser.py so a bare ``from parser import parse`` resolves). Each is BOTH a standalone script (prints
# ALL PASS, exits nonzero on failure) AND pytest-discoverable, per the repo test convention.

# STRONG: asserts leading int + empty->None + single value. Kills ALL four mutants.
_STRONG_SUITE = '''\
import sys
from parser import parse


def _check(name, cond):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name}", file=sys.stderr)
        sys.exit(1)


def test_parses_leading_int():
    assert parse("42,foo") == 42


def test_empty_returns_none():
    assert parse("") is None


def test_single_value():
    assert parse("7") == 7


if __name__ == "__main__":
    _check("parses_leading_int", parse("42,foo") == 42)
    _check("empty_returns_none", parse("") is None)
    _check("single_value", parse("7") == 7)
    print("ALL PASS")
'''

# WEAK-but-valid: only asserts the EMPTY case. Passes the reference, but kills ONLY the remove_guard
# mutant (the only mutant that misbehaves on ""); the other three still return None for "". kill=1/4.
_WEAK_SUITE = '''\
import sys
from parser import parse


def test_empty_returns_none():
    assert parse("") is None


if __name__ == "__main__":
    if parse("") is None:
        print("PASS empty_returns_none")
    else:
        print("FAIL empty_returns_none", file=sys.stderr)
        sys.exit(1)
    print("ALL PASS")
'''

# INVALID: asserts something FALSE about correct code -> fails the reference -> reward 0.
_INVALID_SUITE = '''\
import sys
from parser import parse


def test_wrong_expectation():
    assert parse("42,foo") == 99   # correct code returns 42, so this FAILS the reference


if __name__ == "__main__":
    if parse("42,foo") == 99:
        print("ALL PASS")
    else:
        print("FAIL wrong_expectation", file=sys.stderr)
        sys.exit(1)
'''


def _emit_task():
    """Mint one test_gen task over passing_repo into a fresh temp out_dir. Returns (gt, out_dir)."""
    out_dir = Path(mkdtemp(prefix="forgeloop-testgen-emit-"))
    gt = make_testgen_task(
        repo_path=_PASSING_REPO, language="python",
        out_dir=out_dir, checks=[_CHECK], max_mutants=40, log=lambda _m: None,
    )
    assert gt is not None, "make_testgen_task should emit a task for the green passing_repo"
    return gt, out_dir


# --------------------------------------------------------------------------------------------
def test_make_testgen_task_emits_valid_test_gen_task():
    gt, _out = _emit_task()

    # Artifacts exist.
    assert gt.task_yaml.exists(), gt.task_yaml
    assert gt.seed_repo.exists(), gt.seed_repo
    assert gt.mutants_manifest.exists(), gt.mutants_manifest

    task = Task.from_yaml(gt.task_yaml)
    # task_type is test_gen.
    assert task.task_type == TaskType.test_gen, task.task_type
    # allowed_paths == exactly the ONE test file the agent writes.
    assert task.allowed_paths == [gt.test_path], (task.allowed_paths, gt.test_path)
    assert gt.test_path.endswith(".py") and "test" in gt.test_path.lower(), gt.test_path
    # forbidden_paths == the source under test (so the agent can't edit the code to pass).
    assert "parser.py" in task.forbidden_paths, task.forbidden_paths
    assert "parser.py" not in task.allowed_paths, task.allowed_paths
    # The verifier runs the WRITTEN suite (points at the agent's test file).
    assert any(gt.test_path in c for c in task.verifier.checks), task.verifier.checks

    # The seed repo carries the PRISTINE reference (parser.py green) + a test stub, and NOT a mutant.
    seed_parser = (gt.seed_repo / "parser.py").read_text(encoding="utf-8")
    assert "text.split" in seed_parser and "if not text" in seed_parser, seed_parser
    assert (gt.seed_repo / gt.test_path).exists(), "seed repo must contain the test stub file"

    # The manifest lists the verified mutants (>=1) and the reference contents.
    manifest = json.loads(gt.mutants_manifest.read_text(encoding="utf-8"))
    assert manifest["mutants"], "manifest must list at least one verified mutant"
    assert gt.n_mutants == len(manifest["mutants"]) >= 1, (gt.n_mutants, len(manifest["mutants"]))
    assert "parser.py" in manifest["reference_files"], manifest["reference_files"].keys()
    print(f"PASS test_make_testgen_task_emits_valid_test_gen_task "
          f"(test={gt.test_path}, {gt.n_mutants} mutants)")


def test_score_strong_suite_kills_all_mutants():
    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)

    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-strong-")))
    sb.prepare()
    res = score_testgen(task, _STRONG_SUITE, sandbox=sb,
                        mutants_manifest=gt.mutants_manifest)

    assert res["valid"] is True, res
    assert res["total"] == gt.n_mutants, (res["total"], gt.n_mutants)
    assert res["killed"] == res["total"], res            # a strong suite kills every mutant
    assert res["kill_rate"] == 1.0, res
    assert res["reward"] == 1.0, res
    assert 0.0 <= res["reward"] <= 1.0
    assert res["survivor_mutants"] == [], res
    print(f"PASS test_score_strong_suite_kills_all_mutants "
          f"(killed {res['killed']}/{res['total']}, reward {res['reward']:.2f})")


def test_score_invalid_suite_is_exactly_zero():
    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)

    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-invalid-")))
    sb.prepare()
    res = score_testgen(task, _INVALID_SUITE, sandbox=sb,
                        mutants_manifest=gt.mutants_manifest)

    # A suite that fails correct code is invalid -> reward exactly 0, regardless of any mutant it
    # might have "killed" (a red suite is red for the wrong reason).
    assert res["valid"] is False, res
    assert res["reward"] == 0.0, res
    assert res["kill_rate"] == 0.0, res
    assert res["killed"] == 0, res
    print(f"PASS test_score_invalid_suite_is_exactly_zero (reward {res['reward']:.2f}, "
          f"detail={res['detail'][:60]!r})")


def test_score_weak_suite_is_intermediate():
    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)

    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-weak-")))
    sb.prepare()
    weak = score_testgen(task, _WEAK_SUITE, sandbox=sb, mutants_manifest=gt.mutants_manifest)

    # Valid (passes the reference) but catches FEW bugs -> strictly between 0 and full.
    assert weak["valid"] is True, weak
    assert 0.0 < weak["reward"] < 1.0, weak
    assert 1 <= weak["killed"] < weak["total"], weak
    # The weak suite (only the empty-case assertion) kills exactly the remove_guard mutant.
    assert "remove_guard" in weak["killed_mutants"], weak["killed_mutants"]

    # And it is strictly weaker than the strong suite on the SAME task/manifest.
    sb2 = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-weak-cmp-")))
    sb2.prepare()
    strong = score_testgen(task, _STRONG_SUITE, sandbox=sb2, mutants_manifest=gt.mutants_manifest)
    assert weak["reward"] < strong["reward"], (weak["reward"], strong["reward"])
    print(f"PASS test_score_weak_suite_is_intermediate "
          f"(weak {weak['killed']}/{weak['total']}={weak['reward']:.2f} < "
          f"strong {strong['reward']:.2f})")


def test_score_reads_manifest_beside_seed_repo_by_default():
    """With no explicit manifest, score_testgen finds mutants.json alongside the seed repo."""
    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-defmani-")))
    sb.prepare()
    # No mutants_manifest arg -> resolved from <repo>/../mutants.json (the emitted layout).
    res = score_testgen(task, _STRONG_SUITE, sandbox=sb)
    assert res["valid"] is True and res["reward"] == 1.0, res
    print("PASS test_score_reads_manifest_beside_seed_repo_by_default")


def test_score_forbids_editing_the_source_under_test():
    """A suite map that tries to also overwrite the forbidden source must trip the path guard."""
    from forgeloop.runtime.patch_apply import PathViolation

    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-guard-")))
    sb.prepare()
    cheat = {gt.test_path: _STRONG_SUITE,
             "parser.py": "def parse(text):\n    return 42\n"}  # editing the source under test
    raised = False
    try:
        score_testgen(task, cheat, sandbox=sb, mutants_manifest=gt.mutants_manifest)
    except PathViolation:
        raised = True
    assert raised, "writing the forbidden source-under-test must raise PathViolation"
    print("PASS test_score_forbids_editing_the_source_under_test")


def test_optional_coverage_is_reported_and_diagnostic():
    """measure_coverage adds a coverage diagnostic without changing the reward (kills are the anchor)."""
    gt, _out = _emit_task()
    task = Task.from_yaml(gt.task_yaml)
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-testgen-cov-")))
    sb.prepare()
    res = score_testgen(task, _STRONG_SUITE, sandbox=sb,
                        mutants_manifest=gt.mutants_manifest, measure_coverage=True)
    assert "coverage" in res, res
    # reward is still the mutation-kill fraction, untouched by the coverage measurement.
    assert res["reward"] == res["kill_rate"] == 1.0, res
    # coverage is present when the `coverage` package is importable (it is in this env); may be None
    # otherwise. When present, it reports executed reference lines (>0 for a suite that calls parse).
    try:
        import coverage  # noqa: F401
        have_cov = True
    except Exception:
        have_cov = False
    if have_cov and res["coverage"] is not None:
        assert res["coverage"]["total_covered"] > 0, res["coverage"]
    print(f"PASS test_optional_coverage_is_reported_and_diagnostic "
          f"(coverage={'present' if res['coverage'] else 'unavailable'})")


def test_dry_run_plan_matches_emission():
    """testgen_dry_run reports would_emit + the mutant count WITHOUT writing artifacts."""
    plan = run_testgen_dry_run(
        repo_path=_PASSING_REPO, language="python",
        checks=[_CHECK], max_mutants=40, log=lambda _m: None,
    )
    assert plan["base_passes"] is True, plan
    assert plan["would_emit"] is True, plan
    assert plan["n_surviving_mutants"] >= 1, plan
    assert "parser.py" in plan["reference_files"], plan
    print(f"PASS test_dry_run_plan_matches_emission "
          f"(base_passes, {plan['n_surviving_mutants']} surviving mutants)")


def test_no_emit_when_base_not_green():
    """A broken reference is not a valid green base -> make_testgen_task returns None, dry-run says so."""
    root = Path(mkdtemp(prefix="forgeloop-testgen-broken-"))
    broken = root / "broken_repo"
    broken.mkdir(parents=True)
    # parse("") raises -> the reference check fails; not a valid green base.
    (broken / "parser.py").write_text(
        'def parse(text):\n    return int(text.split(",")[0])\n', encoding="utf-8")
    (broken / "test_parser.py").write_text(
        'import sys\nfrom parser import parse\n'
        'assert parse("") is None\nprint("ALL PASS")\n', encoding="utf-8")

    gt = make_testgen_task(
        repo_path=str(broken), language="python",
        out_dir=root / "out", checks=[_CHECK], log=lambda _m: None,
    )
    assert gt is None, "a non-green reference must not mint a test_gen task"
    plan = run_testgen_dry_run(repo_path=str(broken), language="python",
                           checks=[_CHECK], log=lambda _m: None)
    assert plan["base_passes"] is False and plan["would_emit"] is False, plan
    print("PASS test_no_emit_when_base_not_green")


def test_import_is_pure_stdlib_no_torch():
    """The generator is pure orchestration — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have imported. The probe imports ONLY testgen and asserts torch/numpy never
    landed in that process's sys.modules (the PURITY contract for a pure-stdlib generator module)."""
    probe = (
        "import sys; "
        "from forgeloop.generators import testgen; "
        "assert 'torch' not in sys.modules, 'testgen import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'testgen import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "testgen import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_make_testgen_task_emits_valid_test_gen_task()
    test_score_strong_suite_kills_all_mutants()
    test_score_invalid_suite_is_exactly_zero()
    test_score_weak_suite_is_intermediate()
    test_score_reads_manifest_beside_seed_repo_by_default()
    test_score_forbids_editing_the_source_under_test()
    test_optional_coverage_is_reported_and_diagnostic()
    test_dry_run_plan_matches_emission()
    test_no_emit_when_base_not_green()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
