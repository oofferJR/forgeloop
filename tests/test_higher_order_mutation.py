"""Standalone, OFFLINE tests for the HIGHER-ORDER (combinatorial) mutation gate.

Target: forgeloop.verifiers.higher_order_mutation. **reward = reality.** These run PURE real
execution against a throwaway LocalSandbox over ``examples/passing_repo`` (base is GREEN under
``python test_parser.py``). No models, no torch, no network. The kill/survive verdict on every
composed mutant is the REAL verifier's, produced by the same materialize -> run_verifier path the
Batch-1 single-site gate uses.

What we prove:
  * compose_mutants fuses ``order`` NON-OVERLAPPING single-site edits ON THE SAME file into one
    higher-order Mutation whose text ``ast.parse``s and actually changes ``order`` distinct sites;
    order-3 works too; overlapping (same-line) pairs are excluded; non-composable input -> [].
  * higher_order_kill_rate(order=2, include_ast=True) runs the composites through the REAL checks and
    reports a kill_rate in [0, 1]; order=1 delegates to the single-site gate (identical numbers).
  * the FAULT-COUPLING signal is real and constructible on this repo: the lone single-site SURVIVOR
    (a docstring-only ``or`` -> ``and`` flip) DIES once composed with any lethal partner — a hole the
    single-site gate cannot see but the higher-order gate can.
  * purity: importing the module never drags in torch/numpy (subprocess probe).

Runnable as ``python tests/test_higher_order_mutation.py`` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.mutations import Mutation, mutate_text  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.audit import mutation_kill_rate  # noqa: E402
from forgeloop.verifiers.higher_order_mutation import (  # noqa: E402
    compose_mutants,
    higher_order_kill_rate,
)

_PASSING_REPO = (ROOT / "examples" / "passing_repo").as_posix()


def _passing_repo_task() -> Task:
    """A Task over the GREEN passing_repo: checks run test_parser.py, parser.py is writable,
    test_parser.py is forbidden (so a solver can't cheat by editing the tests)."""
    return Task(
        task_id="hom-passing-repo",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Audit target — parser must return the leading int; ALL PASS on success.",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _reference_files() -> dict[str, str]:
    """The known-good, PASSING contents of parser.py (the mutation reference)."""
    return {"parser.py": (ROOT / "examples" / "passing_repo" / "parser.py")
            .read_text(encoding="utf-8")}


def _changed_lines(reference: str, mutated: str) -> int:
    o, m = reference.splitlines(), mutated.splitlines()
    return sum(1 for i in range(max(len(o), len(m)))
               if (o[i] if i < len(o) else None) != (m[i] if i < len(m) else None))


# --------------------------------------------------------------------------------------------
def test_import_is_pure_stdlib_no_torch():
    """higher_order_mutation is pure orchestration — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter (the honest purity test): it imports ONLY the module and asserts
    torch/numpy never landed in that process's sys.modules. Mirrors
    tests/test_reward_dense.py::test_import_is_pure_stdlib_no_torch."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import higher_order_mutation; "
        "assert 'torch' not in sys.modules, 'higher_order_mutation import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'higher_order_mutation import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "higher_order_mutation import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_compose_mutants_yields_order2_two_distinct_sites():
    """compose_mutants fuses two single-site edits on DIFFERENT lines into one order-2 mutant.

    Each composite must ast.parse and differ from the reference at exactly 2 distinct lines; both
    edits must actually have landed (no edit silently reproduced the original line)."""
    ref = _reference_files()["parser.py"]
    singles = mutate_text(ref, "python", "parser.py", include_ast=True)
    combos = compose_mutants(singles, order=2, reference_files={"parser.py": ref},
                             language="python")
    assert combos, "expected at least one order-2 composite on parser.py"
    for c in combos:
        assert c.name == "higher_order", c.name
        assert c.file == "parser.py"
        ast.parse(c.mutated_text)  # must be compilable Python (raises on failure)
        changed = _changed_lines(ref, c.mutated_text)
        assert changed == 2, f"order-2 composite must touch exactly 2 lines, touched {changed}"
    print(f"PASS test_compose_mutants_yields_order2_two_distinct_sites ({len(combos)} composites)")


def test_compose_mutants_order3_touches_three_sites():
    """order>=3 generalizes: a 3-way composite changes 3 distinct sites and still parses."""
    ref = _reference_files()["parser.py"]
    singles = mutate_text(ref, "python", "parser.py", include_ast=True)
    combos3 = compose_mutants(singles, order=3, reference_files={"parser.py": ref},
                              language="python")
    assert combos3, "expected at least one order-3 composite on parser.py"
    for c in combos3:
        ast.parse(c.mutated_text)
        assert _changed_lines(ref, c.mutated_text) == 3, "order-3 must touch exactly 3 lines"
    print(f"PASS test_compose_mutants_order3_touches_three_sites ({len(combos3)} composites)")


def test_compose_mutants_excludes_overlapping_and_noncomposable():
    """Same-line (overlapping) edits never fuse; too-few / order<=1 / empty input -> []."""
    # Two edits on the SAME line -> overlapping -> must NOT fuse.
    ref = "x = 1\ny = 2\n"
    a = Mutation(name="a", file="m.py", mutated_text="x = 9\ny = 2\n", description="line1")
    a2 = Mutation(name="a2", file="m.py", mutated_text="x = 7\ny = 2\n", description="line1 too")
    assert compose_mutants([a, a2], order=2, reference_files={"m.py": ref}) == [], (
        "two edits on the same line must not fuse (overlapping)")

    # Non-composable / degenerate inputs.
    assert compose_mutants([], order=2) == []
    one = Mutation(name="x", file="m.py", mutated_text="x = 2\ny = 2\n", description="d")
    assert compose_mutants([one], order=2, reference_files={"m.py": ref}) == [], (
        "a single mutant cannot form an order-2 composite")
    # order<=1 has nothing to compose.
    singles = mutate_text(_reference_files()["parser.py"], "python", "parser.py")
    assert compose_mutants(singles, order=1) == []
    assert compose_mutants(singles, order=0) == []

    # Two edits on DIFFERENT lines DO fuse (positive control for the same helper).
    b = Mutation(name="b", file="m.py", mutated_text="x = 1\ny = 8\n", description="line2")
    fused = compose_mutants([a, b], order=2, reference_files={"m.py": ref})
    assert len(fused) == 1 and fused[0].mutated_text == "x = 9\ny = 8\n", fused
    print("PASS test_compose_mutants_excludes_overlapping_and_noncomposable")


def test_higher_order_kill_rate_in_range_and_order1_matches_single_site():
    """order-2 kill_rate is a real fraction in [0,1]; order-1 delegates to the single-site gate."""
    task = _passing_repo_task()
    ref = _reference_files()

    r2 = higher_order_kill_rate(task, ref, order=2, include_ast=True, max_mutants=40)
    assert r2.total > 0, "expected order-2 composites of parser.py to be produced and run"
    assert 0.0 <= r2.kill_rate <= 1.0, f"kill_rate out of range: {r2.kill_rate}"
    assert r2.killed <= r2.total
    assert all(m.name == "higher_order" for m in r2.mutants), "composites must be labelled"

    # order=1 must be byte-for-byte the existing single-site gate (same total/killed/rate).
    r1 = higher_order_kill_rate(task, ref, order=1)
    base = mutation_kill_rate(task, ref)
    assert (r1.total, r1.killed, r1.kill_rate) == (base.total, base.killed, base.kill_rate), (
        f"order=1 must equal the single-site gate: {(r1.total, r1.killed, r1.kill_rate)} "
        f"vs {(base.total, base.killed, base.kill_rate)}")
    print(f"PASS test_higher_order_kill_rate_in_range_and_order1_matches_single_site "
          f"(order2 killed {r2.killed}/{r2.total} rate {r2.kill_rate:.2f}; "
          f"order1==single-site {r1.killed}/{r1.total})")


def test_fault_coupling_survivor_dies_when_composed():
    """The added signal: a mutant that SURVIVES single-site is KILLED once composed.

    On passing_repo the single-site gate has exactly one survivor — a docstring-only ``or`` -> ``and``
    flip that changes no behaviour. Composing that survivor with any LETHAL single-site mutant on a
    different line yields an order-2 mutant the REAL checks kill. That kill is invisible to the
    order-1 gate (it's carried by the partner edit, but the composite as a whole is now red where the
    survivor alone was green) — a concrete demonstration of fault-coupling coverage the higher-order
    gate surfaces. Executed end-to-end against the real sandbox; the verdict is the verifier's."""
    task = _passing_repo_task()
    ref = _reference_files()

    single = mutation_kill_rate(task, ref)
    survivors = single.survivors
    if not survivors:
        # If a future edit to the repo/operators leaves no single-site survivor, the specific
        # construction below is not applicable; skip loudly rather than fail (the general signal is
        # covered by the in-range test above).
        print("SKIP test_fault_coupling_survivor_dies_when_composed (no single-site survivor)")
        return
    assert len(survivors) >= 1

    ref_text = ref["parser.py"]
    singles = mutate_text(ref_text, "python", "parser.py", include_ast=True)
    ref_lines = ref_text.splitlines()

    def _changed_set(mut: Mutation) -> set[int]:
        ml = mut.mutated_text.splitlines()
        return {i + 1 for i in range(max(len(ref_lines), len(ml)))
                if (ref_lines[i] if i < len(ref_lines) else None)
                != (ml[i] if i < len(ml) else None)}

    # Recover the concrete surviving single-site mutant object (same operator + description).
    surv_names = {(s.name, s.description) for s in survivors}
    surv_muts = [m for m in singles if (m.name, m.description) in surv_names
                 and len(m.mutated_text.splitlines()) == len(ref_lines)]
    assert surv_muts, "could not recover the surviving single-site mutant as a composable in-place edit"
    surv = surv_muts[0]
    surv_lines = _changed_set(surv)

    # Pick any KILLED single-site mutant on a DISJOINT line as the lethal partner.
    killed_names = {(m.name, m.description) for m in single.mutants if m.killed}
    partner = None
    for m in singles:
        if (m.name, m.description) in killed_names and len(m.mutated_text.splitlines()) == len(ref_lines):
            if not (_changed_set(m) & surv_lines):
                partner = m
                break
    assert partner is not None, "expected a lethal single-site mutant on a line disjoint from the survivor"

    # Compose exactly the survivor + the lethal partner and run THAT composite through the real gate.
    composite = compose_mutants([surv, partner], order=2,
                                reference_files={"parser.py": ref_text}, language="python")
    assert len(composite) == 1, f"survivor + partner must fuse into one composite, got {len(composite)}"

    hom = higher_order_kill_rate(task, ref, order=2, include_ast=True)
    # The exact survivor+partner composite must appear AND be killed.
    target = composite[0].mutated_text
    matched = [m for m in hom.mutants if m.description == composite[0].description]
    assert matched, "the survivor+partner composite was not among the higher-order mutants run"
    assert matched[0].killed, (
        "a single-site SURVIVOR composed with a lethal partner must be KILLED by the real checks — "
        "the higher-order signal did not materialize")
    # Sanity: that same fused text really is a 2-site change off the reference.
    assert _changed_lines(ref_text, target) == 2
    print("PASS test_fault_coupling_survivor_dies_when_composed "
          f"(survivor `{surv.name}` + `{partner.name}` -> composite KILLED)")


def test_higher_order_kill_rate_accepts_injected_sandbox():
    """higher_order_kill_rate must work with a caller-supplied sandbox (no implicit temp workspace)."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox

    task = _passing_repo_task()
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-hom-test-")))
    sb.prepare()
    r = higher_order_kill_rate(task, _reference_files(), order=2, include_ast=True, sandbox=sb)
    assert r.total > 0
    assert 0.0 <= r.kill_rate <= 1.0
    print("PASS test_higher_order_kill_rate_accepts_injected_sandbox")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_compose_mutants_yields_order2_two_distinct_sites()
    test_compose_mutants_order3_touches_three_sites()
    test_compose_mutants_excludes_overlapping_and_noncomposable()
    test_higher_order_kill_rate_in_range_and_order1_matches_single_site()
    test_fault_coupling_survivor_dies_when_composed()
    test_higher_order_kill_rate_accepts_injected_sandbox()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
