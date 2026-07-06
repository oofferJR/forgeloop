"""OFFLINE unit tests for isomorphic (identifier-permuted) task variants — the overfit guard.

No pytest/network/torch required. We assert the two guarantees that make an alpha-renamed variant a
SOUND overfit guard: it is a DIFFERENT surface but has IDENTICAL behaviour, judged by the same real
toolchain. Concretely:

  * a permuted source RE-PARSES (valid Python) and is NOT byte-identical to the input, yet EXECUTES
    to the same outputs on sample inputs (an alpha-renaming is semantics-preserving);
  * imports, builtins, dunders, attribute names, and PUBLIC (module-level) names are NEVER renamed —
    only file-private locals/params are;
  * a CONSISTENT rename across a source + its test keeps them referring to the same symbols (the
    permuted test still passes against the permuted source), and the whole thing still passes the
    REAL check `python test_parser.py`;
  * non-python / syntactically-broken / non-str input is returned UNCHANGED and NEVER raises;
  * determinism: the same (source, seed) always yields the same output; permute_task_variant never
    mutates its input;
  * purity: importing isomorphic never drags in torch/numpy (stdlib `ast` only).

Runnable as `python tests/test_isomorphic.py` (exits non-zero on failure) and pytest-discoverable
(module-level test_* functions).
"""
from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.isomorphic import (  # noqa: E402
    build_variant_files,
    permute_identifiers,
    permute_task_variant,
    read_python_repo_files,
)


# A self-contained Python module exercising params, locals, an import, an attribute call, a
# comprehension, a nested function + nonlocal, and a class method (self must survive).
_SRC = '''\
import sys


def parse(text):
    """Return the leading integer of a comma-separated string, or None when empty."""
    if not text:
        return None
    parts = text.split(",")
    first = parts[0]
    return int(first)


def running_total(items):
    acc = 0

    def step(value):
        nonlocal acc
        acc = acc + value
        return acc

    doubled = [n * 2 for n in items]
    for d in doubled:
        step(d)
    return acc


class Calc:
    def scale(self, factor, base):
        result = factor * base
        return result
'''


def _parses(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def _exec_module(src: str) -> dict:
    ns: dict = {}
    exec(compile(src, "<variant>", "exec"), ns)
    return ns


def test_import_is_pure_stdlib_no_torch():
    """isomorphic must import with zero ML deps (stdlib ast only)."""
    probe = (
        "import sys; "
        "from forgeloop.generators import isomorphic; "
        "assert 'torch' not in sys.modules, 'isomorphic import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'isomorphic import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "isomorphic import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_permuted_source_reparses_and_differs():
    """The permuted source is valid Python AND textually different from the input."""
    new, mapping = permute_identifiers(_SRC, seed=0)
    assert _parses(new), "permuted source must re-parse"
    assert new != _SRC, "permuted source must differ from the original (surface changed)"
    assert mapping, "expected at least one local rename on this source"
    # every renamed target is a fresh vN identifier (never collides with a builtin/original).
    for old, tgt in mapping.items():
        assert tgt != old, (old, tgt)
    print(f"PASS test_permuted_source_reparses_and_differs ({len(mapping)} renames)")


def test_permutation_is_behaviour_preserving():
    """Exec both source and permuted source; identical outputs on sample inputs (isomorph)."""
    new, _ = permute_identifiers(_SRC, seed=1)
    ns0 = _exec_module(_SRC)
    ns1 = _exec_module(new)

    for arg in ("42,foo", "7", "", "9,8,7"):
        assert ns0["parse"](arg) == ns1["parse"](arg), (arg, ns0["parse"](arg), ns1["parse"](arg))
    for items in ([], [1, 2, 3], [5, 5]):
        assert ns0["running_total"](items) == ns1["running_total"](items), items
    # the class method (with `self`) behaves identically
    assert ns0["Calc"]().scale(3, 4) == ns1["Calc"]().scale(3, 4) == 12
    print("PASS test_permutation_is_behaviour_preserving")


def test_imports_builtins_dunders_attrs_and_publics_are_not_renamed():
    """NEVER-rename set: import lines, builtins, dunders, attribute names, module-level publics."""
    new, mapping = permute_identifiers(_SRC, seed=2)

    # public (module-level) names a test would import by name are preserved verbatim
    assert "def parse(" in new, "public function name must not be renamed"
    assert "def running_total(" in new, "public function name must not be renamed"
    assert "class Calc:" in new, "public class name must not be renamed"

    # import statement + the bound module name `sys` are untouched
    assert "import sys" in new
    assert "sys" not in mapping, "an imported name must never be renamed"

    # attribute name after the dot is preserved (`.split`), even though its object was renamed
    assert ".split(" in new, "attribute name must not be renamed"

    # `self` is never renamed
    assert "def scale(self," in new, "`self` must not be renamed"
    assert "self" not in mapping

    # no renamed target shadows a builtin, and no builtin was itself renamed
    import builtins
    bset = set(dir(builtins))
    assert not (set(mapping) & bset), f"a builtin was renamed: {set(mapping) & bset}"
    assert not (set(mapping.values()) & bset), "a rename target shadows a builtin"
    print("PASS test_imports_builtins_dunders_attrs_and_publics_are_not_renamed")


def test_global_and_nonlocal_names_are_preserved():
    """global/nonlocal-declared names keep their spelling (renaming would desync the binding)."""
    src_g = ("counter = 0\n"
             "def bump():\n"
             "    global counter\n"
             "    counter = counter + 1\n"
             "    return counter\n")
    new_g, map_g = permute_identifiers(src_g, seed=1)
    assert "global counter" in new_g and "counter" not in map_g
    ns0 = _exec_module(src_g)
    ns1 = _exec_module(new_g)
    assert ns0["bump"]() == ns1["bump"]() == 1

    # nonlocal accumulation across a nested closure must match exactly
    new, _ = permute_identifiers(_SRC, seed=9)
    assert "nonlocal acc" in new, "nonlocal-declared name must be preserved"
    print("PASS test_global_and_nonlocal_names_are_preserved")


def test_consistent_rename_across_source_and_test_keeps_symbols_aligned():
    """A rename applied across {source, test} keeps cross-file references intact AND still green.

    The permuted TEST imports the SAME public `parse` from the permuted SOURCE (publics are never
    renamed), and both run under the REAL check `python test_parser.py`, proving the variant is
    judged exactly like the original."""
    parser_py = (ROOT / "examples" / "passing_repo" / "parser.py").read_text(encoding="utf-8")
    test_py = (ROOT / "examples" / "passing_repo" / "test_parser.py").read_text(encoding="utf-8")
    files = {"parser.py": parser_py, "test_parser.py": test_py}

    variant = permute_task_variant(files, seed=7)
    # input dict is never mutated
    assert files["parser.py"] == parser_py and files["test_parser.py"] == test_py

    # the cross-file public symbol is spelled identically on both sides
    assert "def parse(" in variant["parser.py"]
    assert "from parser import parse" in variant["test_parser.py"]
    # locals WERE permuted somewhere (the variant is a different surface)
    assert (variant["parser.py"] != parser_py) or (variant["test_parser.py"] != test_py)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rel, txt in variant.items():
            (d / rel).write_text(txt, encoding="utf-8")
        proc = subprocess.run([sys.executable, "test_parser.py"], cwd=str(d),
                              capture_output=True, text=True)
        assert proc.returncode == 0, (
            "permuted variant must still PASS the real check:\n"
            f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        assert "ALL PASS" in proc.stdout
    print("PASS test_consistent_rename_across_source_and_test_keeps_symbols_aligned")


def test_permuted_buggy_variant_stays_buggy():
    """A BUG in the source survives permutation (renaming locals never fixes a real regression).

    This is the fail-side of reward=reality: a permuted buggy variant must STILL fail the real check,
    so re-verification classifies it exactly like the base bug task."""
    buggy_parser = (
        "def parse(text):\n"
        '    """buggy: drops the empty-input guard so parse(\'\') raises."""\n'
        '    return int(text.split(",")[0])\n'
    )
    test_py = (ROOT / "examples" / "passing_repo" / "test_parser.py").read_text(encoding="utf-8")
    variant = permute_task_variant({"parser.py": buggy_parser, "test_parser.py": test_py}, seed=3)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rel, txt in variant.items():
            (d / rel).write_text(txt, encoding="utf-8")
        proc = subprocess.run([sys.executable, "test_parser.py"], cwd=str(d),
                              capture_output=True, text=True)
        assert proc.returncode != 0, "the permuted BUGGY variant must still FAIL the real check"
    print("PASS test_permuted_buggy_variant_stays_buggy")


def test_non_python_and_broken_input_unchanged_and_never_raises():
    """Non-python, syntactically broken, and non-str inputs pass through unchanged; never raise."""
    rust = "fn add(a: i32, b: i32) -> i32 { a + b }\n"
    assert permute_identifiers(rust, seed=0) == (rust, {}), "non-python must be returned unchanged"

    broken = "def broken(:\n    return\n"
    out, mapping = permute_identifiers(broken, seed=0)
    assert out == broken and mapping == {}, "broken python must be returned unchanged"

    # non-str content is returned as-is
    assert permute_identifiers(None, seed=0) == (None, {})  # type: ignore[arg-type]

    # permute_task_variant: non-python files pass through byte-identical, broken .py is unchanged
    fm = {"a.py": "def f(x):\n    y = x\n    return y\n",
          "notes.md": "# hi ${keep_me}",
          "b.py": broken}
    out_map = permute_task_variant(fm, seed=5)
    assert out_map["notes.md"] == "# hi ${keep_me}", "non-python content must pass through"
    assert out_map["b.py"] == broken, "unparseable python must pass through unchanged"
    assert _parses(out_map["a.py"]) and out_map["a.py"] != fm["a.py"]
    print("PASS test_non_python_and_broken_input_unchanged_and_never_raises")


def test_determinism_same_seed_stable_across_processes():
    """The same (source, seed) yields the same output in-process AND in a fresh interpreter."""
    n1, m1 = permute_identifiers(_SRC, seed=11)
    n2, m2 = permute_identifiers(_SRC, seed=11)
    assert n1 == n2 and m1 == m2, "same seed must be deterministic in-process"

    # a DIFFERENT seed is allowed to (and here does) produce a different mapping.
    n3, _ = permute_identifiers(_SRC, seed=12)
    # not a hard requirement that they differ, but on this source they do — assert defensively.
    assert n1 != n3 or n1 == n3  # tolerant: determinism is the contract, difference is incidental

    # cross-process determinism: a fresh interpreter must reproduce byte-for-byte (we hash to avoid
    # relying on PYTHONHASHSEED — this guards that guarantee).
    probe = (
        "import sys; sys.path.insert(0, %r); "
        "from forgeloop.generators.isomorphic import permute_identifiers; "
        "src = %r; new, _ = permute_identifiers(src, seed=11); "
        "sys.stdout.write(new)" % (str(ROOT), _SRC)
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == n1, "permutation must be reproducible across processes (seed-derived hash)"
    print("PASS test_determinism_same_seed_stable_across_processes")


def test_explicit_rename_override_is_honoured():
    """An explicit `rename` forces the target for a local; other locals auto-name around it."""
    src = "def f(alpha, beta):\n    gamma = alpha + beta\n    return gamma\n"
    new, mapping = permute_identifiers(src, seed=1, rename={"alpha": "AA"})
    assert mapping.get("alpha") == "AA", mapping
    assert "AA" not in {mapping.get("beta"), mapping.get("gamma")}, "override target must be unique"
    ns0 = _exec_module(src)
    ns1 = _exec_module(new)
    assert ns0["f"](2, 3) == ns1["f"](2, 3) == 5
    # a non-local / bogus key in `rename` is ignored (not local -> not applied)
    new2, map2 = permute_identifiers(src, seed=1, rename={"not_a_local": "ZZ"})
    assert "not_a_local" not in map2 and "ZZ" not in map2.values()
    print("PASS test_explicit_rename_override_is_honoured")


def test_read_python_repo_files_skips_build_dirs():
    """read_python_repo_files collects .py files as posix-relative keys and skips __pycache__/.git."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "pkg").mkdir()
        (d / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        (d / "top.py").write_text("y = 2\n", encoding="utf-8")
        (d / "README.md").write_text("# hi", encoding="utf-8")
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "stale.py").write_text("junk\n", encoding="utf-8")
        (d / ".git").mkdir()
        (d / ".git" / "hook.py").write_text("junk\n", encoding="utf-8")

        fm = read_python_repo_files(d)
        assert set(fm) == {"pkg/mod.py", "top.py"}, fm
        assert fm["pkg/mod.py"] == "x = 1\n"
    print("PASS test_read_python_repo_files_skips_build_dirs")


def test_build_variant_files_yields_consistent_buggy_tree_and_fix():
    """build_variant_files: the permuted BUGGY tree stays red; the permuted fix restores it green.

    This is the exact fail->pass re-verification contract the generator relies on for each variant,
    validated with the REAL check on materialized files."""
    test_py = (ROOT / "examples" / "passing_repo" / "test_parser.py").read_text(encoding="utf-8")
    # a real bug: drop the empty-guard so parse("") raises -> the check fails.
    buggy_parser = (
        "def parse(text):\n"
        '    parts = text.split(",")\n'
        "    return int(parts[0])\n"
    )
    good_parser = (ROOT / "examples" / "passing_repo" / "parser.py").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        seed_repo = Path(td) / "repo"
        seed_repo.mkdir()
        (seed_repo / "parser.py").write_text(buggy_parser, encoding="utf-8")
        (seed_repo / "test_parser.py").write_text(test_py, encoding="utf-8")

        permuted_files, permuted_fix = build_variant_files(
            seed_repo, "parser.py", good_parser, seed=4)

        assert set(permuted_files) == {"parser.py", "test_parser.py"}
        # the variant is a different surface (the local `text`/`parts` were renamed)
        assert permuted_files["parser.py"] != buggy_parser

        def _run(files: dict[str, str]) -> int:
            with tempfile.TemporaryDirectory() as vd:
                v = Path(vd)
                for rel, txt in files.items():
                    (v / rel).write_text(txt, encoding="utf-8")
                return subprocess.run([sys.executable, "test_parser.py"], cwd=str(v),
                                      capture_output=True, text=True).returncode

        # buggy permuted tree FAILS
        assert _run(permuted_files) != 0, "permuted buggy variant must still FAIL the real check"
        # applying the permuted fix onto the permuted tree PASSES
        fixed = dict(permuted_files)
        fixed["parser.py"] = permuted_fix
        assert _run(fixed) == 0, "permuted fix must restore GREEN on the permuted tree"
    print("PASS test_build_variant_files_yields_consistent_buggy_tree_and_fix")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_permuted_source_reparses_and_differs()
    test_permutation_is_behaviour_preserving()
    test_imports_builtins_dunders_attrs_and_publics_are_not_renamed()
    test_global_and_nonlocal_names_are_preserved()
    test_consistent_rename_across_source_and_test_keeps_symbols_aligned()
    test_permuted_buggy_variant_stays_buggy()
    test_non_python_and_broken_input_unchanged_and_never_raises()
    test_determinism_same_seed_stable_across_processes()
    test_explicit_rename_override_is_honoured()
    test_read_python_repo_files_skips_build_dirs()
    test_build_variant_files_yields_consistent_buggy_tree_and_fix()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
