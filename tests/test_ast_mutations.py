"""OFFLINE unit tests for the SWE-smith-style AST mutation families (stdlib ast only).

No pytest/network/torch required. We assert:
  * every family yields VALID, re-parseable, CHANGED Python (ast.parse the result),
  * gut_function_body / remove_* actually change behaviour (the symbol/body is gone),
  * combine_mutations fuses two single-site edits into one multi-site diff touching 2 lines,
  * a non-python language -> [], a syntactically-broken input -> [] (NEVER raises),
  * purity: importing ast_mutations never drags in torch/numpy.

Runnable as `python tests/test_ast_mutations.py` (exits non-zero on failure) and
pytest-discoverable (module-level test_* functions).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.ast_mutations import (  # noqa: E402
    AST_OPERATORS,
    _recover_original,
    ast_mutate_text,
    combine_mutations,
    delete_statement,
    gut_function_body,
    negate_compare,
    remove_class,
    remove_function,
    swap_binop,
)
from forgeloop.generators.mutations import Mutation  # noqa: E402


_SRC = '''\
def add(a, b):
    total = a + b
    return total


def choose(x):
    if x > 0:
        return "pos"
    return "nonpos"


def is_equal(a, b):
    return a == b


class Helper:
    def scale(self, v):
        return v * 2
'''


def _parses(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def test_import_is_pure_stdlib_no_torch():
    """ast_mutations must import with zero ML deps (stdlib ast only)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.generators import ast_mutations; "
        "assert 'torch' not in sys.modules, 'ast_mutations import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'ast_mutations import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "ast_mutations import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def _tree():
    return ast.parse(_SRC)


def test_every_family_yields_valid_changed_python():
    """Each operator returns Mutations whose mutated_text re-parses and differs from the source."""
    ops = [gut_function_body, swap_binop, negate_compare,
           remove_function, remove_class, delete_statement]
    baseline = ast.unparse(ast.parse(_SRC))
    for op in ops:
        muts = op(_tree(), _SRC, "m.py")
        assert muts, f"{op.__name__} produced no candidates on the sample source"
        for m in muts:
            assert isinstance(m, Mutation), op.__name__
            assert m.file == "m.py", op.__name__
            assert _parses(m.mutated_text), f"{op.__name__} produced non-parseable Python"
            assert m.mutated_text != baseline, f"{op.__name__} produced a no-op (== original)"
    print("PASS test_every_family_yields_valid_changed_python")


def test_gut_function_body_drops_behaviour():
    """Gutting `add` makes it `return None` — its original body is gone."""
    muts = gut_function_body(_tree(), _SRC, "m.py")
    # find the candidate that gutted `add`
    gutted = None
    for m in muts:
        mod = ast.parse(m.mutated_text)
        fn = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "add")
        if (len(fn.body) == 1 and isinstance(fn.body[0], ast.Return)
                and isinstance(fn.body[0].value, ast.Constant)
                and fn.body[0].value.value is None):
            gutted = m
            break
    assert gutted is not None, "expected a candidate that guts add() to `return None`"
    # the original `total = a + b` assignment must be gone
    assert "total = a + b" not in gutted.mutated_text
    print("PASS test_gut_function_body_drops_behaviour")


def test_swap_and_negate_flip_operators():
    """swap_binop flips `+`->`-`; negate_compare flips `==`->`!=`."""
    swaps = swap_binop(_tree(), _SRC, "m.py")
    # at least one candidate turns `a + b` into `a - b`
    assert any("a - b" in m.mutated_text for m in swaps), \
        "swap_binop should offer a + -> - candidate"

    negs = negate_compare(_tree(), _SRC, "m.py")
    assert any("a != b" in m.mutated_text for m in negs), \
        "negate_compare should offer == -> != candidate"
    # also flips `x > 0` to `x <= 0`
    assert any("x <= 0" in m.mutated_text for m in negs), \
        "negate_compare should offer > -> <= candidate"
    print("PASS test_swap_and_negate_flip_operators")


def test_remove_function_and_class_delete_the_symbol():
    """PR-revert family: removing `add` / `Helper` deletes that top-level symbol."""
    fn_muts = remove_function(_tree(), _SRC, "m.py")
    assert any(
        all(not (isinstance(n, ast.FunctionDef) and n.name == "add")
            for n in ast.parse(m.mutated_text).body)
        for m in fn_muts
    ), "remove_function should offer a candidate with `add` deleted"

    cls_muts = remove_class(_tree(), _SRC, "m.py")
    assert cls_muts, "remove_class should find the Helper class"
    for m in cls_muts:
        mod = ast.parse(m.mutated_text)
        assert not any(isinstance(n, ast.ClassDef) and n.name == "Helper" for n in mod.body), \
            "remove_class candidate should drop `Helper`"
    print("PASS test_remove_function_and_class_delete_the_symbol")


def test_delete_statement_drops_one_statement():
    """delete_statement removes exactly one statement and stays parseable."""
    muts = delete_statement(_tree(), _SRC, "m.py")
    assert muts, "delete_statement should find a multi-statement block"
    # the candidate that drops `total = a + b` from add()'s 2-statement body
    assert any("total = a + b" not in m.mutated_text and _parses(m.mutated_text)
               for m in muts), "expected a candidate dropping the `total` assignment"
    print("PASS test_delete_statement_drops_one_statement")


def test_combine_mutations_yields_multisite_two_line_diff():
    """combine_mutations fuses two single-site edits touching DIFFERENT lines into one patch."""
    cands = ast_mutate_text(_SRC, "python", "m.py")
    combos = combine_mutations(cands, k=2, max_out=50)
    assert combos, "expected at least one fused multi-site mutation"

    orig_lines = ast.unparse(ast.parse(_SRC)).splitlines()
    for c in combos:
        assert c.name == "combine_mutations"
        assert _parses(c.mutated_text), "fused mutation must still parse"
        mut_lines = c.mutated_text.splitlines()
        # count changed lines vs the normalized original
        changed = sum(1 for i in range(max(len(orig_lines), len(mut_lines)))
                      if (orig_lines[i] if i < len(orig_lines) else None)
                      != (mut_lines[i] if i < len(mut_lines) else None))
        assert changed >= 2, f"fused mutation should touch >= 2 lines, touched {changed}"
    print(f"PASS test_combine_mutations_yields_multisite_two_line_diff ({len(combos)} fused)")


def test_combine_mutations_needs_two_candidates():
    """k>=2 with fewer than k candidates yields [] (never raises)."""
    assert combine_mutations([], k=2) == []
    one = Mutation(name="x", file="m.py", mutated_text="a = 2\n", description="d")
    assert combine_mutations([one], k=2) == []
    print("PASS test_combine_mutations_needs_two_candidates")


def test_combine_mutations_fuses_the_minimal_k2_pair():
    """REGRESSION: exactly two same-length single-site edits on DIFFERENT lines MUST fuse.

    Previously `_recover_original` majority-voted, and with only 2 candidates every mutated
    line tied 1-1 with the original; `max` picked the MUTATED value as the 'original', which
    baked each edit into the recovered original, dropped both edits, and produced ZERO combos.
    We assert both the public fusion AND the underlying recovery are now correct."""
    true_original = "x = 1\ny = 2\nz = 3\n"
    a = Mutation(name="editA", file="m.py",
                 mutated_text="x = 99\ny = 2\nz = 3\n", description="A edits line 1")
    b = Mutation(name="editB", file="m.py",
                 mutated_text="x = 1\ny = 88\nz = 3\n", description="B edits line 2")

    # With the TRUE original threaded in, the k=2 pair fuses into exactly one 2-site mutation.
    combos = combine_mutations([a, b], k=2, original_text=true_original)
    assert len(combos) == 1, f"expected exactly one fused mutation, got {len(combos)}"
    fused = combos[0]
    assert fused.name == "combine_mutations"
    assert fused.mutated_text == "x = 99\ny = 88\nz = 3\n", (
        f"both edits must land on the TRUE original; got {fused.mutated_text!r}")

    # And even WITHOUT the threaded original, the fallback recovery must never fabricate a wrong
    # original: on a 1-1 tie it returns None (so it under-produces rather than emitting garbage).
    assert _recover_original([a, b]) is None, (
        "2-candidate recovery ties every mutated line 1-1; it must refuse (None), not guess")

    print("PASS test_combine_mutations_fuses_the_minimal_k2_pair")


def test_recover_original_strict_majority_rejects_ties():
    """`_recover_original` demands a strict majority per line; any tie -> None."""
    # 3 candidates, each mutating a DIFFERENT line -> every line has a 2-vote majority original.
    base = ["a = 1", "b = 2", "c = 3", "d = 4"]

    def _mut(line_idx: int, val: str) -> Mutation:
        lines = list(base)
        lines[line_idx] = val
        return Mutation(name=f"m{line_idx}", file="f.py",
                        mutated_text="\n".join(lines) + "\n", description="d")

    good = [_mut(0, "a = 91"), _mut(1, "b = 92"), _mut(2, "c = 93")]
    assert _recover_original(good) == "\n".join(base) + "\n", (
        "with a clear per-line majority the true original must be recovered")

    # Two candidates that mutate the SAME line to DIFFERENT values with a 3rd untouched voter
    # would 1-1-1 tie that line -> ambiguous -> None (never silently pick one).
    tied = [_mut(0, "a = 91"), _mut(0, "a = 92"), _mut(1, "b = 93")]
    assert _recover_original(tied) is None, "a tied line must make recovery bail (None)"

    print("PASS test_recover_original_strict_majority_rejects_ties")


def test_non_python_returns_empty():
    """A non-python language yields [] from the registry entry point."""
    rust = "fn add(a: i32, b: i32) -> i32 { a + b }\n"
    assert ast_mutate_text(rust, "rust", "lib.rs") == []
    assert ast_mutate_text(_SRC, "rust", "m.py") == []
    print("PASS test_non_python_returns_empty")


def test_broken_python_returns_empty_and_never_raises():
    """A syntactically-broken input yields [] and NEVER raises, from every operator."""
    broken = "def broken(:\n    return\n"
    assert ast_mutate_text(broken, "python", "m.py") == []
    # each operator directly must also be crash-free on broken input
    for op in AST_OPERATORS.values():
        assert op(None, broken, "m.py") == []
    print("PASS test_broken_python_returns_empty_and_never_raises")


def test_ast_mutate_text_dedupes_and_selects_operators():
    """The entry point dedupes and honours an operator whitelist."""
    only_swap = ast_mutate_text(_SRC, "python", "m.py", operators=["swap_binop"])
    assert only_swap and all(m.name == "swap_binop" for m in only_swap)
    # unknown operator names are ignored (no crash, no output)
    assert ast_mutate_text(_SRC, "python", "m.py", operators=["does_not_exist"]) == []
    # dedupe: mutated_texts are unique per (name, text)
    allm = ast_mutate_text(_SRC, "python", "m.py")
    keys = [f"{m.name}::{m.mutated_text}" for m in allm]
    assert len(keys) == len(set(keys)), "ast_mutate_text emitted duplicate mutations"
    print("PASS test_ast_mutate_text_dedupes_and_selects_operators")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_every_family_yields_valid_changed_python()
    test_gut_function_body_drops_behaviour()
    test_swap_and_negate_flip_operators()
    test_remove_function_and_class_delete_the_symbol()
    test_delete_statement_drops_one_statement()
    test_combine_mutations_yields_multisite_two_line_diff()
    test_combine_mutations_needs_two_candidates()
    test_combine_mutations_fuses_the_minimal_k2_pair()
    test_recover_original_strict_majority_rejects_ties()
    test_non_python_returns_empty()
    test_broken_python_returns_empty_and_never_raises()
    test_ast_mutate_text_dedupes_and_selects_operators()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
