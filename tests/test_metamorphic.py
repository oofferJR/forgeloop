"""Standalone, OFFLINE tests for the METAMORPHIC oracle-robustness probe
(forgeloop.verifiers.metamorphic).

These probes HARDEN the judge: **reward = reality.** They RE-EXECUTE the real verifier on the
KNOWN-GOOD reference under perturbations a sound test must be BLIND to (process env vars; benign,
behavior-preserving source reformatting) and flag any perturbation that flips green -> red. All runs
are pure real execution against a throwaway LocalSandbox. No models, no torch, no network.

Distinct from Batch-4 forgeloop/verifiers/determinism.py (nondeterminism / order-dependence on a
FIXED input) — see the metamorphic module docstring. Here the semantics are held fixed while the
WRONG variable (env / benign formatting) is changed.

Coverage:
  * ROBUST task (examples/passing_repo, green under ``python test_parser.py``): the check asserts
    real behavior, so it is invariant to every env + reformatting perturbation -> robustness_score
    == 1.0, not fragile.
  * SOURCE-FRAGILE oracle: a synthetic repo whose check greps the source and FAILS if any trailing
    comment was appended (asserts "no trailing comment exists"). The benign reformat perturbation
    flips it green -> red -> it is FLAGGED with the reformat perturbation named.
  * ENV-FRAGILE oracle: a synthetic repo whose check FAILS when TZ is set in the environment (a
    verdict that depends on the wall-clock timezone, which it must not). The TZ perturbation flips it
    green -> red -> it is FLAGGED, and os.environ is restored afterwards (no leak).
  * base-not-green -> early return with base_green == False, no perturbations run.
  * purity: importing the module does NOT drag in torch/numpy (subprocess check).

Runnable as ``python tests/test_metamorphic.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.metamorphic import metamorphic_report  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PASSING_REPO = (_REPO_ROOT / "examples" / "passing_repo").as_posix()


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------
def _robust_task() -> Task:
    """A Task over the GREEN passing_repo whose check asserts REAL behavior (robust oracle)."""
    return Task(
        task_id="metamorphic-robust",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Robust oracle — parser must return the leading int.",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _robust_reference() -> dict[str, str]:
    return {"parser.py": (_REPO_ROOT / "examples" / "passing_repo" / "parser.py")
            .read_text(encoding="utf-8")}


def _make_fragile_repo(kind: str) -> tuple[Path, dict[str, str]]:
    """Build a throwaway repo with a synthetically FRAGILE check and return (repo_dir, reference).

    kind="source": the check greps parser.py and FAILS if a trailing comment was appended — i.e. it
                   asserts "no trailing comment exists", so the benign reformat perturbation flips it.
    kind="env":    the check FAILS if the TZ env var is set — a verdict that depends on the timezone,
                   so the TZ env perturbation flips it. (Green when TZ is unset, which it is at rest.)

    The repo is a plain directory (prepare_workspace inits a throwaway git repo from it). parser.py
    is the only writable source and the sole reference file; the check lives in a separate file that
    is not part of the reference, so reformatting only ever touches parser.py.
    """
    repo = Path(mkdtemp(prefix=f"forgeloop-metamorphic-{kind}-"))
    # A correct, behavior-carrying source. Its exact bytes are what the source-fragile check pins.
    parser_src = (
        "def parse(text):\n"
        "    return int(text.split(',')[0])\n"
    )
    (repo / "parser.py").write_text(parser_src, encoding="utf-8")

    if kind == "source":
        # FRAGILE: assert the source contains NO appended trailing comment. Invariant to nothing —
        # a benign reformat (append a '# ...' line) makes 'metamorphic probe' appear and fails it.
        check_src = (
            "import sys\n"
            "src = open('parser.py', encoding='utf-8').read()\n"
            "# fragile: depends on the exact source bytes, not on behavior\n"
            "if 'metamorphic probe' in src or src.rstrip().endswith('#'):\n"
            "    print('FAIL trailing_comment_present', file=sys.stderr); sys.exit(1)\n"
            "# still exercise real behavior so the oracle is otherwise legitimate\n"
            "from parser import parse\n"
            "assert parse('42,foo') == 42\n"
            "print('ALL PASS')\n"
        )
    elif kind == "env":
        # FRAGILE: fail if TZ is set in the environment. A sound test must ignore TZ entirely.
        check_src = (
            "import os, sys\n"
            "if os.environ.get('TZ'):\n"
            "    print('FAIL tz_is_set', file=sys.stderr); sys.exit(1)\n"
            "from parser import parse\n"
            "assert parse('42,foo') == 42\n"
            "print('ALL PASS')\n"
        )
    else:  # pragma: no cover - guard against a typo in a caller
        raise ValueError(f"unknown fragile kind: {kind}")

    (repo / "check_fragile.py").write_text(check_src, encoding="utf-8")
    reference = {"parser.py": parser_src}
    return repo, reference


def _fragile_task(repo: Path, task_id: str) -> Task:
    return Task(
        task_id=task_id,
        repo_url=repo.as_posix(),
        base_commit="HEAD",
        language="python",
        issue_text="Synthetic fragile oracle for the metamorphic probe.",
        allowed_paths=["parser.py"],
        forbidden_paths=["check_fragile.py"],
        verifier=VerifierSpec(checks=["python check_fragile.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _prepared_sandbox(task: Task) -> LocalSandbox:
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-metamorphic-sb-")))
    sb.prepare()
    return sb


# A set of string keys whose ITERATION ORDER is a deterministic function of PYTHONHASHSEED (set
# iteration order is hash-randomized, unlike insertion-ordered dicts). Order is stable at a fixed
# seed and DIFFERS between seed 0 and seed 1 — the classic silent Python flake.
_HASHSEED_KEYS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]


def _seed0_set_order() -> list[str]:
    """Compute list(set(_HASHSEED_KEYS)) as produced UNDER PYTHONHASHSEED=0, in a fresh interpreter.

    We bake THIS order into the fragile check so the check is green exactly at seed 0 (which is what
    deterministic_env pins in production) and red at any other seed — without hard-coding a
    platform/Python-version-specific order into the test source.
    """
    import os
    src = f"s = set({_HASHSEED_KEYS!r}); print(list(s))"
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    proc = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"seed-0 probe failed: {proc.stderr!r}"
    order = eval(proc.stdout.strip())  # a list literal we just printed; safe (our own output)
    assert isinstance(order, list) and set(order) == set(_HASHSEED_KEYS)
    return order


def _make_hashseed_fragile_repo() -> tuple[Path, dict[str, str]]:
    """Build a repo whose check's verdict DEPENDS on PYTHONHASHSEED (set iteration order).

    The check asserts list(set(_HASHSEED_KEYS)) equals the order produced at seed 0. It is GREEN at
    seed 0 (what deterministic_env pins) and RED at seed 1 — a genuinely hashseed-fragile oracle that
    determinism.py (fixed input) would call stable but metamorphic MUST flag. It also exercises real
    behavior (parse) so it is otherwise a legitimate check.
    """
    repo = Path(mkdtemp(prefix="forgeloop-metamorphic-hashseed-"))
    parser_src = "def parse(text):\n    return int(text.split(',')[0])\n"
    (repo / "parser.py").write_text(parser_src, encoding="utf-8")

    expected = _seed0_set_order()
    check_src = (
        "import sys\n"
        f"keys = {_HASHSEED_KEYS!r}\n"
        f"expected = {expected!r}\n"
        "order = list(set(keys))  # set iteration order is PYTHONHASHSEED-dependent\n"
        "if order != expected:\n"
        "    print('FAIL hashseed_order_changed', order, file=sys.stderr); sys.exit(1)\n"
        "from parser import parse\n"
        "assert parse('42,foo') == 42\n"
        "print('ALL PASS')\n"
    )
    (repo / "check_fragile.py").write_text(check_src, encoding="utf-8")
    return repo, {"parser.py": parser_src}


def _deterministic_env_fragile_task(repo: Path, task_id: str) -> Task:
    """Like _fragile_task but with deterministic_env=True (opts the task into the seed layer)."""
    return Task(
        task_id=task_id,
        repo_url=repo.as_posix(),
        base_commit="HEAD",
        language="python",
        issue_text="Synthetic hashseed-fragile oracle under deterministic_env=True.",
        allowed_paths=["parser.py"],
        forbidden_paths=["check_fragile.py"],
        verifier=VerifierSpec(checks=["python check_fragile.py"], deterministic_env=True),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


# --------------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------------
def test_robust_oracle_scores_one_and_is_not_fragile():
    """A sound check (asserts real behavior) survives every env + reformatting perturbation."""
    task = _robust_task()
    report = metamorphic_report(task, _robust_reference(), sandbox=_prepared_sandbox(task))

    assert report.base_green is True, "passing_repo base must be GREEN for this probe"
    assert report.total > 0, "expected env + source perturbations to run"
    # Every perturbation preserved the green verdict.
    assert report.robustness_score == 1.0, (
        f"robust oracle should score 1.0, got {report.robustness_score:.2f}; "
        f"fragile: {report.fragile_perturbations}")
    assert report.fragile is False
    assert report.fragile_perturbations == []
    # Both perturbation classes were exercised.
    kinds = {p.kind for p in report.perturbations}
    assert kinds == {"env", "source"}, f"expected both env and source perturbations, got {kinds}"
    assert report.preserved == report.total
    print(f"PASS test_robust_oracle_scores_one_and_is_not_fragile "
          f"(robustness {report.robustness_score:.2f}, {report.total} perturbations preserved)")


def test_source_fragile_oracle_is_flagged_by_reformat():
    """A check that greps the source (asserts 'no trailing comment') flips green -> red on reformat."""
    repo, reference = _make_fragile_repo("source")
    task = _fragile_task(repo, "metamorphic-source-fragile")
    report = metamorphic_report(task, reference, sandbox=_prepared_sandbox(task))

    assert report.base_green is True, "the fragile repo's untouched reference must be green"
    assert report.fragile is True, "a source-grepping check must be flagged fragile"
    assert report.robustness_score < 1.0, report.robustness_score
    # The breaking perturbation is the reformat of parser.py, and it is a SOURCE perturbation.
    reformat_name = "reformat::parser.py"
    assert reformat_name in report.fragile_perturbations, (
        f"expected {reformat_name!r} flagged, got {report.fragile_perturbations}")
    by_name = {p.name: p for p in report.perturbations}
    assert by_name[reformat_name].kind == "source"
    assert by_name[reformat_name].verdict_preserved is False
    # The env perturbations do NOT touch the source, so this env-insensitive check survives them.
    env_perts = [p for p in report.perturbations if p.kind == "env"]
    assert all(p.verdict_preserved for p in env_perts), (
        "env perturbations should not affect a purely source-fragile check")
    print(f"PASS test_source_fragile_oracle_is_flagged_by_reformat "
          f"(robustness {report.robustness_score:.2f}, fragile: {report.fragile_perturbations})")


def test_env_fragile_oracle_is_flagged_and_environ_restored():
    """A check whose verdict depends on TZ is flagged, and os.environ is left untouched afterwards."""
    saved_tz = os.environ.get("TZ")  # capture to prove no leak regardless of pre-existing value
    try:
        repo, reference = _make_fragile_repo("env")
        task = _fragile_task(repo, "metamorphic-env-fragile")
        report = metamorphic_report(task, reference, sandbox=_prepared_sandbox(task))

        assert report.base_green is True, "the env-fragile repo's untouched reference must be green"
        assert report.fragile is True, "a TZ-dependent check must be flagged fragile"
        assert report.robustness_score < 1.0, report.robustness_score
        # The TZ perturbations broke the verdict; they are ENV perturbations.
        broke = set(report.fragile_perturbations)
        assert {"tz_utc", "tz_pacific"} & broke, (
            f"expected a TZ perturbation flagged, got {report.fragile_perturbations}")
        by_name = {p.name: p for p in report.perturbations}
        assert by_name["tz_utc"].kind == "env"
        assert by_name["tz_utc"].verdict_preserved is False
        # The benign reformat does not set TZ, so the source perturbation survives.
        src_perts = [p for p in report.perturbations if p.kind == "source"]
        assert all(p.verdict_preserved for p in src_perts), (
            "source reformat should not affect a purely TZ-fragile check")
    finally:
        after_tz = os.environ.get("TZ")
        # restore the test's own view no matter what, then assert the module didn't leak.
        if saved_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved_tz
    assert after_tz == saved_tz, (
        f"metamorphic_report leaked TZ into os.environ: was {saved_tz!r}, after {after_tz!r}")
    print(f"PASS test_env_fragile_oracle_is_flagged_and_environ_restored "
          f"(robustness {report.robustness_score:.2f}, fragile: {report.fragile_perturbations})")


def test_deterministic_env_task_hashseed_fragility_still_flagged():
    """REGRESSION (Batch-7): a deterministic_env=True task whose only check is PYTHONHASHSEED-fragile
    must STILL be flagged fragile — the seed layer must not silently mask the env perturbations.

    The bug: LocalSandbox.run re-layers the deterministic seed env (PYTHONHASHSEED=0, TZ=UTC, LC_ALL=C
    …) ON TOP of os.environ for an opted-in task, overriding every env perturbation the probe applied
    via os.environ. So hashseed_0/hashseed_1/tz_* all reported verdict_preserved=True unconditionally
    and robustness_score inflated to a false 1.0 — a genuinely hashseed-fragile oracle was certified
    'robust'. The fix suppresses the seed layer WHILE the probe delivers an env perturbation (the probe
    owns the env), so hashseed_1 actually reaches the check and flips it green -> red.

    We build a check that greps a set's iteration order (green at the seed-0 the layer pins, red at
    seed 1), opt the task into deterministic_env, and assert the probe FLAGS it fragile with the
    hashseed_1 perturbation named. This is the honest signal: the verdict secretly depends on a var a
    sound test must ignore, and only production's frozen seed was hiding it.
    """
    import os
    saved = {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "TZ", "LC_ALL", "LANG")}
    try:
        repo, reference = _make_hashseed_fragile_repo()
        task = _deterministic_env_fragile_task(repo, "metamorphic-detenv-hashseed")
        # Sanity: the task really did opt into the seed layer (else this test proves nothing).
        assert task.verifier.deterministic_env is True

        report = metamorphic_report(task, reference, sandbox=_prepared_sandbox(task))

        # Base runs with the seed layer on (PYTHONHASHSEED=0) -> the seed-0 order matches -> GREEN.
        assert report.base_green is True, (
            "base must be green: deterministic_env pins PYTHONHASHSEED=0, matching the check")
        # The headline: the hashseed fragility is NOT masked — the probe flags it.
        assert report.fragile is True, (
            "a hashseed-fragile check must be flagged even under deterministic_env=True "
            f"(robustness={report.robustness_score}, fragile={report.fragile_perturbations})")
        assert report.robustness_score < 1.0, (
            f"robustness must reflect the flipped perturbation, not a masked 1.0: "
            f"{report.robustness_score}")
        assert "hashseed_1" in report.fragile_perturbations, (
            f"the seed-1 perturbation must reach the check and break it; "
            f"flagged: {report.fragile_perturbations}")
        # hashseed_0 sets the SAME seed the layer would (0), so it stays preserved — proving the
        # perturbations really ran (not blanket-failed) and only the wrong-seed one broke.
        by_name = {p.name: p for p in report.perturbations}
        assert by_name["hashseed_0"].verdict_preserved is True, (
            "seed-0 perturbation matches the pinned seed and must stay green")
        assert by_name["hashseed_1"].verdict_preserved is False
        # The deterministic_env flag must be RESTORED on the task's verifier after the probe (the fix
        # toggles it around each env-perturbed run and restores it in finally).
        assert task.verifier.deterministic_env is True, (
            "the probe must restore deterministic_env=True after suppressing it for the env runs")
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    # And no env leak into the parent process from the perturbation delivery.
    assert os.environ.get("PYTHONHASHSEED") == saved["PYTHONHASHSEED"], "PYTHONHASHSEED leaked"
    print(f"PASS test_deterministic_env_task_hashseed_fragility_still_flagged "
          f"(robustness {report.robustness_score:.2f}, fragile: {report.fragile_perturbations})")


def test_base_not_green_returns_early():
    """When the reference is NOT green, the probe returns early with base_green=False, no runs."""
    # Point a passing_repo task at a WRONG reference that fails the real checks.
    task = _robust_task()
    task.task_id = "metamorphic-base-red"
    broken_reference = {"parser.py": "def parse(text):\n    return None\n"}  # fails assertions
    report = metamorphic_report(task, broken_reference, sandbox=_prepared_sandbox(task))

    assert report.base_green is False, "a failing reference must report base_green=False"
    assert report.perturbations == [], "no perturbations should run when the base is not green"
    assert report.fragile is False and report.fragile_perturbations == []
    assert report.robustness_score == 1.0, "not-applicable -> not fragile (score 1.0)"
    print("PASS test_base_not_green_returns_early")


def test_empty_reference_returns_early():
    """An empty reference map is trivially not-applicable: base_green=False, no perturbations."""
    task = _robust_task()
    report = metamorphic_report(task, {}, sandbox=_prepared_sandbox(task))
    assert report.base_green is False
    assert report.perturbations == []
    assert report.robustness_score == 1.0
    print("PASS test_empty_reference_returns_early")


def test_no_torch_imported():
    """The metamorphic probe is pure orchestration — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest purity test: it imports
    ONLY the module and asserts torch/numpy never landed in that process's sys.modules."""
    probe = (
        "import sys; "
        "from forgeloop.verifiers import metamorphic; "
        "assert 'torch' not in sys.modules, 'metamorphic import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'metamorphic import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(_REPO_ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "metamorphic import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_no_torch_imported")


def main() -> int:
    test_no_torch_imported()
    test_robust_oracle_scores_one_and_is_not_fragile()
    test_source_fragile_oracle_is_flagged_by_reformat()
    test_env_fragile_oracle_is_flagged_and_environ_restored()
    test_deterministic_env_task_hashseed_fragility_still_flagged()
    test_base_not_green_returns_early()
    test_empty_reference_returns_early()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
