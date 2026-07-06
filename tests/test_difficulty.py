"""OFFLINE unit tests for difficulty-controlled / learnable-frontier task generation (Upgrade 2).

PURE stdlib target: forgeloop/generators/difficulty.py's estimate/frontier_target/frontier_weight path
imports only `math` (+ a lazy passthrough to the pure-stdlib curriculum), so these tests run with ZERO
ML deps (no torch/numpy). We test the difficulty math DIRECTLY over the exact grounded inputs the
generator has on hand at emit time (mutation_name, failure_type from classify_failure, and the applied
mutation's site/file counts).

What we prove (all grounded in EXECUTED properties, no model):
  * estimate_difficulty is in [0, 1] and deterministic (identical inputs -> identical float).
  * MORE sites and MORE files -> strictly HIGHER difficulty (harder to fully localize).
  * a fault that got FURTHER through the real toolchain is harder: a ran-then-assertion test_failure
    scores strictly ABOVE a parse/syntax break at the same mutation family.
  * subtler mutation families (guard removal, off-by-one) score above blatant ones (gut / removed def)
    at the same failure stage.
  * frontier_target band logic: in-band kept, out-of-band rejected, inclusive endpoints, band<=0 is
    exact-equality, out-of-range difficulty is clamped.
  * frontier_weight passthrough == curriculum.frontier_weight (single source of truth; peaks at 0.5).
  * the FAILURE-STAGE ranks stay in sync with reward_dense.FAILURE_TIER (shared executed categories).
  * probe_difficulty: with a mock solver returns 1 - pass_rate over the REAL loop (offline, no model);
    with solver=None returns None (no probe).
  * import boundary: importing difficulty (and calling estimate/frontier_target) drags in no torch.

Runnable as `python tests/test_difficulty.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators import difficulty  # noqa: E402
from forgeloop.generators.difficulty import (  # noqa: E402
    estimate_difficulty,
    frontier_target,
    frontier_weight,
    probe_difficulty,
)


# ---------------------------------------------------------------------------------------------------
# A self-contained, dependency-free PASSING python repo (mirrors tests/test_generator.py) so the
# probe_difficulty test can generate a real task and run its offline mock solver against the REAL
# verifier — no SDK/API key/network.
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


def test_import_is_pure_stdlib_no_torch():
    """difficulty's estimate/frontier path must be importable + callable with zero ML deps.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported (e.g. a torch-using test). A clean subprocess is the
    honest test of the purity contract: it imports difficulty, CALLS estimate_difficulty +
    frontier_target + frontier_weight (the whole non-probe surface, incl. the lazy curriculum
    passthrough), and asserts torch/numpy never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.generators import difficulty as d; "
        "x = d.estimate_difficulty('off_by_one', 'test_failure', n_sites=2, n_files=1); "
        "assert 0.0 <= x <= 1.0, x; "
        "assert d.frontier_target(x) in (True, False); "
        "assert d.frontier_weight(0.5) > d.frontier_weight(0.9); "
        "assert 'torch' not in sys.modules, 'difficulty import/estimate pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'difficulty import/estimate pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "difficulty import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_estimate_in_unit_interval_and_deterministic():
    """estimate_difficulty always returns [0, 1] and is deterministic (grounded, no model)."""
    families = ["off_by_one", "flip_comparison", "remove_guard", "gut_function_body",
                "remove_function", "combine_mutations", "swap_binop", None, "brand_new_op"]
    ftypes = ["syntax_error", "type_error", "runtime_panic", "test_failure", "timeout",
              "import_error", None, "totally_unknown"]
    for fam in families:
        for ft in ftypes:
            for ns in (1, 2, 5):
                for nf in (1, 2):
                    d1 = estimate_difficulty(fam, ft, n_sites=ns, n_files=nf)
                    d2 = estimate_difficulty(fam, ft, n_sites=ns, n_files=nf)
                    assert 0.0 <= d1 <= 1.0, (fam, ft, ns, nf, d1)
                    assert d1 == d2, ("non-deterministic", fam, ft, ns, nf, d1, d2)
    # degenerate / defensive inputs never crash and stay in range.
    assert 0.0 <= estimate_difficulty(None, None) <= 1.0
    assert 0.0 <= estimate_difficulty("off_by_one", "test_failure", n_sites=0, n_files=0) <= 1.0
    assert 0.0 <= estimate_difficulty("off_by_one", "test_failure", n_sites=-3, n_files=-1) <= 1.0
    print("PASS test_estimate_in_unit_interval_and_deterministic")


def test_more_sites_and_files_are_harder():
    """More mutation sites -> harder; more files -> harder (holding family + failure stage fixed)."""
    fam, ft = "flip_comparison", "test_failure"
    d_1s = estimate_difficulty(fam, ft, n_sites=1, n_files=1)
    d_2s = estimate_difficulty(fam, ft, n_sites=2, n_files=1)
    d_3s = estimate_difficulty(fam, ft, n_sites=3, n_files=1)
    assert d_1s < d_2s < d_3s, (d_1s, d_2s, d_3s)

    d_1f = estimate_difficulty(fam, ft, n_sites=1, n_files=1)
    d_2f = estimate_difficulty(fam, ft, n_sites=1, n_files=2)
    assert d_1f < d_2f, (d_1f, d_2f)

    # a multi-site multi-file fault is harder than either single axis alone.
    d_22 = estimate_difficulty(fam, ft, n_sites=2, n_files=2)
    assert d_22 > d_2s and d_22 > d_2f, (d_22, d_2s, d_2f)
    print("PASS test_more_sites_and_files_are_harder")


def test_deeper_toolchain_failure_is_harder_than_a_parse_break():
    """A fault that RAN and only tripped a test assertion is subtler than one that failed to parse.

    Holding the mutation family + site/file counts fixed, difficulty must be strictly monotone in how
    far the fault got through the real toolchain: syntax < constraint < ran-but-crashed < test_failure.
    These are the exact executed classify_failure labels."""
    fam = "off_by_one"
    syntax = estimate_difficulty(fam, "syntax_error")
    constraint = estimate_difficulty(fam, "type_error")
    ran = estimate_difficulty(fam, "runtime_panic")
    assertion = estimate_difficulty(fam, "test_failure")

    assert syntax < constraint < ran < assertion, (syntax, constraint, ran, assertion)
    # a parse break is the easiest stage; a behavioral test failure is the hardest stage.
    assert syntax < assertion, (syntax, assertion)
    # rust compile error is a stage-0 (early) failure just like a python syntax error.
    assert estimate_difficulty(fam, "rust_compile_error") == syntax, "compile == parse stage"
    print("PASS test_deeper_toolchain_failure_is_harder_than_a_parse_break")


def test_subtler_family_is_harder_at_same_failure_stage():
    """At an identical failure stage + spread, a subtle family outscores a blatant one.

    A dropped guard clause / off-by-one reads as plausible; a gutted function body or a removed def is
    blatant. So guard-removal difficulty > gut-function difficulty when both produced a test_failure."""
    ft = "test_failure"
    guard = estimate_difficulty("remove_guard", ft)
    off1 = estimate_difficulty("off_by_one", ft)
    gut = estimate_difficulty("gut_function_body", ft)
    removed = estimate_difficulty("remove_function", ft)

    assert guard > gut, (guard, gut)
    assert off1 > gut, (off1, gut)
    assert guard > removed and off1 > removed, (guard, off1, removed)
    # an unknown family sits at the neutral midpoint between the subtle and blatant extremes.
    unknown = estimate_difficulty("brand_new_op", ft)
    assert gut < unknown < guard, (gut, unknown, guard)
    print("PASS test_subtler_family_is_harder_at_same_failure_stage")


def test_frontier_target_band_logic():
    """frontier_target keeps in-band tasks, rejects out-of-band, inclusive endpoints, band<=0 exact."""
    # default target=0.5, band=0.25 -> keep [0.25, 0.75].
    assert frontier_target(0.5) is True
    assert frontier_target(0.25) is True          # inclusive lower endpoint
    assert frontier_target(0.75) is True          # inclusive upper endpoint
    assert frontier_target(0.24) is False
    assert frontier_target(0.76) is False
    assert frontier_target(0.0) is False          # too easy -> out of band
    assert frontier_target(1.0) is False          # too hard -> out of band

    # a tighter band around a shifted target.
    assert frontier_target(0.8, target=0.8, band=0.1) is True
    assert frontier_target(0.65, target=0.8, band=0.1) is False
    assert frontier_target(0.7, target=0.8, band=0.1) is True   # 0.7 == 0.8-0.1 endpoint

    # band<=0 degenerates to an exact-equality test at target.
    assert frontier_target(0.5, target=0.5, band=0.0) is True
    assert frontier_target(0.5001, target=0.5, band=0.0) is False

    # out-of-range difficulty is clamped before the comparison (a raw estimate is safe to pass).
    assert frontier_target(1.5, target=0.9, band=0.2) is True   # clamps to 1.0, in [0.7, 1.0]
    assert frontier_target(-0.5, target=0.1, band=0.2) is True  # clamps to 0.0, in [0.0, 0.3]
    print("PASS test_frontier_target_band_logic")


def test_frontier_weight_matches_curriculum_passthrough():
    """frontier_weight is EXACTLY curriculum.frontier_weight (single source of truth for the shape)."""
    from forgeloop.training.curriculum import frontier_weight as cw

    for d in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
        assert frontier_weight(d) == cw(d), (d, frontier_weight(d), cw(d))

    # peaks at the frontier (0.5), zero at "too hard" (1.0), dead_floor at "too easy" (0.0).
    assert frontier_weight(0.5) == 1.0, frontier_weight(0.5)
    assert frontier_weight(1.0) == 0.0, frontier_weight(1.0)
    assert frontier_weight(0.0) == 0.0, frontier_weight(0.0)
    assert frontier_weight(0.0, dead_floor=0.05) == 0.05
    # a mid-frontier task carries strictly more weight than a near-extreme one.
    assert frontier_weight(0.5) > frontier_weight(0.9) > frontier_weight(0.99)
    # dead_floor passthrough only lifts the easy end, never the hard end.
    assert frontier_weight(1.0, dead_floor=0.05) == 0.0
    print("PASS test_frontier_weight_matches_curriculum_passthrough")


def test_failure_stage_ranks_stay_in_sync_with_reward_dense():
    """The failure-stage ranks are the SAME executed categories reward_dense.FAILURE_TIER tiers.

    We copied the mapping (to keep difficulty import-light); this test is the guard that the copy
    never drifts from the shared source of truth."""
    from forgeloop.training.reward_dense import FAILURE_TIER

    assert difficulty._FAILURE_STAGE_RANK == FAILURE_TIER, (
        "difficulty._FAILURE_STAGE_RANK drifted from reward_dense.FAILURE_TIER; keep them in sync")
    print("PASS test_failure_stage_ranks_stay_in_sync_with_reward_dense")


def test_probe_difficulty_none_solver_returns_none():
    """solver=None means "no probe" -> None (never runs anything, never touches the loop)."""
    assert probe_difficulty("/nonexistent/task.yaml", solver=None) is None
    assert probe_difficulty("/nonexistent/task.yaml", solver=None, k=5) is None
    print("PASS test_probe_difficulty_none_solver_returns_none")


def test_probe_difficulty_with_mock_solver_returns_one_minus_pass_rate():
    """A mock solver on a generated task returns 1 - pass_rate over the REAL loop (offline, no model).

    We generate a real verified task from the passing repo (it ships a mock: block: attempt 1 keeps
    the bug -> fail, attempt 2 reverts -> pass, net status failed_then_passed == SOLVED). Probing it
    with solver=lambda task: None (use the embedded mock, no models cfg, no API key) must SOLVE every
    run, so pass_rate == 1.0 and difficulty == 0.0. This exercises the only execution path in the
    module and proves it is fully offline."""
    from forgeloop.generators.generator import generate_tasks

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        repo = _build_passing_repo(root)
        out = root / "out"
        tasks = generate_tasks(
            repo_path=str(repo), language="python",
            verifier_checks=[_CHECK], out_dir=str(out), n=1, log=lambda m: None,
        )
        assert tasks, "expected at least one generated task to probe"
        t = tasks[0]

        # The embedded mock solves the task (fail-then-pass). Probe k=3 times: pass_rate should be 1.0.
        run_root = root / "probe_runs"
        d_solved = probe_difficulty(t.task_yaml, solver=lambda task: None, k=3,
                                    run_root=run_root, log=lambda m: None)
        assert d_solved is not None
        assert 0.0 <= d_solved <= 1.0, d_solved
        assert d_solved == 0.0, (
            f"a task whose mock always solves should probe difficulty 0.0, got {d_solved}")

        # A solver whose run always raises => every run counts as UNSOLVED => difficulty 1.0
        # (fail-soft: a broken run is a miss, not a crash). We force this by pointing run_task at a
        # solver that raises when picking a models cfg.
        def _raising_solver(task):
            raise RuntimeError("simulated solver failure")

        d_missed = probe_difficulty(t.task_yaml, solver=_raising_solver, k=4,
                                    run_root=root / "probe_runs_miss", log=lambda m: None)
        assert d_missed == 1.0, (
            f"a solver that always fails should probe difficulty 1.0, got {d_missed}")
        print(f"PASS test_probe_difficulty_with_mock_solver_returns_one_minus_pass_rate "
              f"(solved->{d_solved}, missed->{d_missed})")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_estimate_in_unit_interval_and_deterministic()
    test_more_sites_and_files_are_harder()
    test_deeper_toolchain_failure_is_harder_than_a_parse_break()
    test_subtler_family_is_harder_at_same_failure_stage()
    test_frontier_target_band_logic()
    test_frontier_weight_matches_curriculum_passthrough()
    test_failure_stage_ranks_stay_in_sync_with_reward_dense()
    test_probe_difficulty_none_solver_returns_none()
    test_probe_difficulty_with_mock_solver_returns_one_minus_pass_rate()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
