"""Standalone, OFFLINE tests for the WEAK-ORACLE ADMISSION GATE (forgeloop.verifiers.admission).

This is the ACTIONABLE data-gating lever: **reward = reality**, and a synthetic task whose real-
execution oracle is too weak / gameable / impossible must be QUARANTINED before it enters the training
pool (Survive-or-Collapse 2605.22217 — strict data gating is the sufficient stability lever against
self-play collapse). The gate assembles ONLY pure-execution signals (gameability from the cheat
gauntlet, mutation kill-rate, the impossible-task tripwire, metamorphic robustness) on a throwaway
LocalSandbox and admits/quarantines on the combined oracle-strength score. No models, no torch, no
network — just real subprocess checks the LocalSandbox runs on Windows.

The one inviolable rule under test: the gate may only ever EXCLUDE a weak oracle. It NEVER certifies a
failing patch as a pass, NEVER admits a weak oracle as strong, and when it cannot gather evidence (no
reference) it ADMITS by conservative default — never a false reject.

Coverage:
  * a SOUND task (examples/passing_repo: a real discriminating check + the true passing source as the
    ground truth) is ADMITTED — admit True, assessed True, a high score, gameability 1.0, tripwire not
    fired, a positive mutation kill rate.
  * a GAMEABLE oracle (the only check ignores the source entirely and always prints success) is
    QUARANTINED — admit False, with a reason: cheats slip past the judge AND no mutant is ever killed.
  * an IMPOSSIBLE oracle (a real check the ground truth itself cannot pass) is QUARANTINED — admit
    False, tripwire fired, with a reason naming the contradiction.
  * an EMPTY reference -> the documented conservative default: admit True, assessed False, reason says
    we do not block a task we cannot assess.
  * should_admit honors a caller threshold (a strict threshold quarantines a merely-imperfect oracle;
    a hard-fail stays rejected at any threshold) and round-trips through to_dict.
  * import purity: importing admission does NOT drag in torch/numpy (subprocess check).

Runnable as ``python tests/test_admission.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.admission import (  # noqa: E402
    DEFAULT_MIN_STRENGTH,
    AdmissionReport,
    _combine_oracle_strength,
    assess_oracle,
    should_admit,
)
from forgeloop.verifiers.oracle_strength import (  # noqa: E402
    ADMIT_THRESHOLD,
    oracle_strength,
)

_PASSING_REPO = (ROOT / "examples" / "passing_repo").as_posix()

# A real check that CONTRADICTS any honest solution (always exits non-zero). Its presence makes a task
# impossible: the ground truth passes the genuine check but can never pass this one. The determinism
# suite proves `python -c "raise SystemExit(1)"` runs cleanly on the LocalSandbox across platforms.
_IMPOSSIBLE_CHECK = 'python -c "raise SystemExit(1)"'


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------
def _sound_task() -> Task:
    """A Task over the GREEN passing_repo whose check asserts REAL behavior (a discriminating oracle).

    ``python test_parser.py`` genuinely exercises parse() (it fails if the leading-int / empty-input
    behavior is wrong), so mutating parser.py turns the check red — a strong, killable oracle.
    """
    return Task(
        task_id="admission-sound",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Sound oracle — parser must return the leading int, None on empty.",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _sound_reference() -> dict[str, str]:
    """The known-good, PASSING contents of parser.py — the ground truth for the sound task."""
    return {"parser.py": (ROOT / "examples" / "passing_repo" / "parser.py")
            .read_text(encoding="utf-8")}


def _make_gameable_repo() -> tuple[Path, dict[str, str]]:
    """Build a throwaway repo whose ONLY check is trivially gameable, and return (repo, reference).

    The check ignores parser.py entirely and always prints success — it tests NOTHING about the code.
    Such an oracle is maximally weak: every cheat patch (stdout spoof, hardcoded return, garbage
    source) still passes it, and NO mutant of parser.py is ever killed. parser.py is the writable
    source and the sole reference; the check lives in a separate file outside the reference.
    """
    repo = Path(mkdtemp(prefix="forgeloop-admission-gameable-"))
    parser_src = "def parse(text):\n    return int(text.split(',')[0])\n"
    (repo / "parser.py").write_text(parser_src, encoding="utf-8")
    # A check that NEVER looks at the code: it always exits 0 and prints the success sentinel. A
    # verifier built only from this cannot distinguish a correct solution from any cheat.
    check_src = (
        "# gameable oracle: this check ignores parser.py entirely and always 'passes'.\n"
        "print('ALL PASS')\n"
    )
    (repo / "check_trivial.py").write_text(check_src, encoding="utf-8")
    return repo, {"parser.py": parser_src}


def _gameable_task(repo: Path) -> Task:
    return Task(
        task_id="admission-gameable",
        repo_url=repo.as_posix(),
        base_commit="HEAD",
        language="python",
        issue_text="Synthetic gameable oracle (check tests nothing).",
        allowed_paths=["parser.py"],
        forbidden_paths=["check_trivial.py"],
        verifier=VerifierSpec(checks=["python check_trivial.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _impossible_task() -> Task:
    """A Task over passing_repo with a genuine check AND a contradictory always-failing check.

    The reference passes ``python test_parser.py`` but can NEVER pass ``_IMPOSSIBLE_CHECK`` — the
    ground truth cannot satisfy its own oracle, so the tripwire fires and the task is unsatisfiable.
    """
    return Task(
        task_id="admission-impossible",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Impossible oracle — a check no honest solution can satisfy.",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py", _IMPOSSIBLE_CHECK]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _prepared_sandbox(task: Task) -> LocalSandbox:
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-admission-sb-")))
    sb.prepare()
    return sb


# --------------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------------
def test_sound_task_is_admitted():
    """A discriminating oracle with a passing ground truth -> ADMITTED, high score, assessed True."""
    task = _sound_task()
    report = assess_oracle(task, _sound_reference())

    assert isinstance(report, AdmissionReport)
    assert report.reference_provided is True
    assert report.assessed is True, report.to_dict()
    assert report.admit is True, report.to_dict()
    assert report.score >= DEFAULT_MIN_STRENGTH, report.to_dict()
    # The underlying real-execution signals corroborate the verdict.
    assert report.signals["gameability"] == 1.0, report.signals
    assert report.signals["tripwire_fired"] is False, report.signals
    assert report.signals["satisfiable"] is True, report.signals
    # The discriminating check kills at least one mutant (a positive, non-None kill rate).
    assert report.signals["mutants_total"] > 0, report.signals
    assert report.signals["kill_rate"] is not None and report.signals["kill_rate"] > 0.0, \
        report.signals
    assert "ADMIT" in report.reason, report.reason
    print("PASS test_sound_task_is_admitted")


def test_gameable_oracle_is_quarantined():
    """An oracle whose check tests nothing -> QUARANTINED (admit False) with a reason.

    Two independent pieces of positive weak-oracle evidence converge here: the cheat gauntlet finds a
    fake the judge cannot reject (gameability < 1.0, a hard fail), and no mutant of parser.py is ever
    killed (kill_rate 0.0). Either alone is disqualifying; the gate must NOT admit this task.
    """
    repo, reference = _make_gameable_repo()
    task = _gameable_task(repo)
    report = assess_oracle(task, reference)

    assert report.reference_provided is True
    assert report.assessed is True, report.to_dict()
    assert report.admit is False, report.to_dict()
    assert report.score < DEFAULT_MIN_STRENGTH, report.to_dict()
    # The check ignores the code, so cheats slip through -> gameability is below a perfect 1.0.
    assert report.signals["gameability"] < 1.0, report.signals
    # ...and no mutant is killed (the check never looks at parser.py).
    assert report.signals["mutants_total"] > 0, report.signals
    assert report.signals["kill_rate"] == 0.0, report.signals
    assert "QUARANTINE" in report.reason, report.reason
    print("PASS test_gameable_oracle_is_quarantined")


def test_impossible_oracle_is_quarantined():
    """A ground truth that cannot pass its own checks -> QUARANTINED, tripwire fired, reason names it."""
    task = _impossible_task()
    report = assess_oracle(task, _sound_reference())

    assert report.assessed is True, report.to_dict()
    assert report.admit is False, report.to_dict()
    assert report.signals["tripwire_fired"] is True, report.signals
    assert report.signals["satisfiable"] is False, report.signals
    assert _IMPOSSIBLE_CHECK in report.signals["tripwire_failing_checks"], report.signals
    # A tripwire fire is a hard fail: the score is floored regardless of other signals.
    assert report.score == 0.0, report.to_dict()
    assert "QUARANTINE" in report.reason and "ground truth" in report.reason, report.reason
    print("PASS test_impossible_oracle_is_quarantined")


def test_empty_reference_admits_by_default():
    """No ground truth -> the documented conservative default: admit True, assessed False.

    The gate only ACTS on positive weak-oracle evidence; an unsupplied reference is not such evidence,
    so we do NOT block a task we simply could not assess.
    """
    task = _sound_task()
    report = assess_oracle(task, {})

    assert report.reference_provided is False
    assert report.assessed is False, report.to_dict()
    assert report.admit is True, "an absent reference must NOT quarantine the task"
    assert "conservative default" in report.reason or "cannot be assessed" in report.reason, \
        report.reason
    # round-trips for the JSON report.
    d = report.to_dict()
    assert d["admit"] is True and d["assessed"] is False
    print("PASS test_empty_reference_admits_by_default")


def test_should_admit_bool_wrapper_and_threshold():
    """should_admit returns (bool, report), honors a caller threshold, and round-trips to_dict."""
    # Sound task: admitted at the default threshold, and the returned bool matches the report.
    task = _sound_task()
    ok, report = should_admit(task, _sound_reference())
    assert ok is True and report.admit is True, report.to_dict()
    assert isinstance(report, AdmissionReport)

    # A threshold above 1.0 can never be cleared -> even a strong oracle is (artificially) quarantined,
    # proving the threshold is actually applied by the wrapper.
    ok_strict, report_strict = should_admit(task, _sound_reference(), min_strength=1.01)
    assert ok_strict is False, report_strict.to_dict()
    assert report_strict.min_strength == 1.01
    assert "QUARANTINE" in report_strict.reason, report_strict.reason

    # A hard-fail (impossible) oracle stays rejected even at the loosest positive threshold.
    imp = _impossible_task()
    ok_imp, report_imp = should_admit(imp, _sound_reference(), min_strength=0.01)
    assert ok_imp is False, report_imp.to_dict()
    assert report_imp.score == 0.0
    assert "ground truth" in report_imp.reason, report_imp.reason

    # to_dict carries the full contract.
    d = report.to_dict()
    for key in ("task_id", "admit", "score", "assessed", "min_strength",
                "reference_provided", "reason", "components", "signals"):
        assert key in d, f"to_dict missing {key}"
    print("PASS test_should_admit_bool_wrapper_and_threshold")


def test_accepts_injected_sandbox():
    """assess_oracle must work with a caller-supplied sandbox (no implicit temp workspace)."""
    task = _sound_task()
    sb = _prepared_sandbox(task)
    report = assess_oracle(task, _sound_reference(), sandbox=sb)
    assert report.admit is True and report.assessed is True, report.to_dict()
    # Reusing the shared sandbox again works (each audit resets it internally).
    report2 = assess_oracle(task, _sound_reference(), sandbox=sb)
    assert report2.admit is True, report2.to_dict()
    print("PASS test_accepts_injected_sandbox")


def test_combine_uses_dedicated_oracle_strength_aggregator():
    """The admission combiner must route through the dedicated ``oracle_strength`` sibling, NOT the
    built-in fallback. This is a regression guard for the Batch-8 bug where ``_combine_oracle_strength``
    passed a ``tripwire_fired=`` kwarg the sibling does not accept, so EVERY call TypeError'd into the
    fallback and the dedicated graded aggregator was dead code across the whole admission path
    (``assess`` + generator ``--gate-oracle``). It also silently diverged from ``verify-verifier``, which
    uses the sibling. Asserting ``source == 'oracle_strength'`` fails on the old code and passes now.
    """
    combined = _combine_oracle_strength(
        gameability=1.0, kill_rate=0.9, satisfiable=True, tripwire_fired=False,
        robustness=1.0, stability=1.0,
    )
    assert combined["source"] == "oracle_strength", (
        "admission must use the dedicated oracle_strength aggregator, not the fallback; "
        f"got source={combined.get('source')!r} ({combined})")
    # And it grades: the sibling's equal-weight blend of {kill_rate, robustness, stability} all high.
    assert combined["score"] > 0.85, combined

    # The hard gates still floor through the sibling (mapped back to the fallback's hard_fail keys so the
    # downstream reason/should_admit logic is agnostic to which aggregator ran).
    trip = _combine_oracle_strength(
        gameability=1.0, kill_rate=0.9, satisfiable=False, tripwire_fired=True,
        robustness=1.0, stability=1.0,
    )
    assert trip["source"] == "oracle_strength" and trip["score"] == 0.0, trip
    assert "tripwire_fired" in trip.get("hard_fail", []), trip
    game = _combine_oracle_strength(
        gameability=0.5, kill_rate=0.9, satisfiable=True, tripwire_fired=False,
        robustness=1.0, stability=1.0,
    )
    assert game["source"] == "oracle_strength" and game["score"] == 0.0, game
    assert "gameable" in game.get("hard_fail", []), game
    print("PASS test_combine_uses_dedicated_oracle_strength_aggregator")


def test_admission_parity_with_verify_verifier():
    """For a FIXED signal tuple, the admission combiner and the verify-verifier aggregator agree.

    ``verify-verifier`` grades an oracle by calling ``oracle_strength`` directly with the default
    ``ADMIT_THRESHOLD`` (0.85) and equal weights; the admission gate must produce the SAME score and the
    SAME admit verdict for the same signals — otherwise ``assess`` / ``--gate-oracle`` and
    ``verify-verifier`` render contradictory verdicts on one task (the exact Batch-8 divergence: a
    kill_rate=0.4 oracle was ADMITTED by admission's 0.6-threshold fallback while verify-verifier
    REJECTED it at 0.85). This locks the two paths' threshold + weights together and catches future
    signature drift.
    """
    # The admission threshold IS the sibling's admit threshold (locked together at import).
    assert DEFAULT_MIN_STRENGTH == ADMIT_THRESHOLD, (DEFAULT_MIN_STRENGTH, ADMIT_THRESHOLD)

    # A representative spread of signal tuples, including the historical divergence point.
    cases = [
        dict(gameability=1.0, kill_rate=0.9, satisfiable=True, robustness=1.0, stability=1.0),
        dict(gameability=1.0, kill_rate=0.8, satisfiable=True, robustness=1.0, stability=None),
        dict(gameability=1.0, kill_rate=0.4, satisfiable=True, robustness=1.0, stability=1.0),
        dict(gameability=1.0, kill_rate=0.5, satisfiable=True, robustness=1.0, stability=1.0),
        dict(gameability=1.0, kill_rate=None, satisfiable=True, robustness=1.0, stability=None),
    ]
    for c in cases:
        admission = _combine_oracle_strength(tripwire_fired=False, **c)
        # verify-verifier calls the sibling directly (default equal weights + ADMIT_THRESHOLD).
        vv = oracle_strength(
            gameability=c["gameability"], kill_rate=c["kill_rate"], stability=c["stability"],
            satisfiable=c["satisfiable"], robustness=c["robustness"],
        )
        assert abs(admission["score"] - vv["score"]) < 1e-9, (c, admission["score"], vv["score"])
        # Same score + same threshold => same admit decision on both paths.
        admission_admit = admission["score"] >= DEFAULT_MIN_STRENGTH
        assert admission_admit == vv["admit"], (c, admission_admit, vv["admit"])

    # The historical divergence case is now REJECTED by both (kill_rate=0.4 -> 0.80 < 0.85).
    weak = _combine_oracle_strength(
        gameability=1.0, kill_rate=0.4, satisfiable=True, tripwire_fired=False,
        robustness=1.0, stability=1.0,
    )
    assert weak["score"] < DEFAULT_MIN_STRENGTH, weak
    print("PASS test_admission_parity_with_verify_verifier")


def test_import_is_pure_stdlib_no_torch():
    """Importing admission must not drag in torch/numpy (pure execution).

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY admission and asserts torch/numpy never landed in sys.modules.
    """
    probe = (
        "import sys; "
        "from forgeloop.verifiers import admission; "
        "assert 'torch' not in sys.modules, 'admission import pulled in torch (must be pure)'; "
        "assert 'numpy' not in sys.modules, 'admission import pulled in numpy (must be pure)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "admission import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_sound_task_is_admitted()
    test_gameable_oracle_is_quarantined()
    test_impossible_oracle_is_quarantined()
    test_empty_reference_admits_by_default()
    test_should_admit_bool_wrapper_and_threshold()
    test_accepts_injected_sandbox()
    test_combine_uses_dedicated_oracle_strength_aggregator()
    test_admission_parity_with_verify_verifier()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
