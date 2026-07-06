"""OFFLINE unit tests for multi-file / coordinated bug composition (Upgrade 1).

No pytest/network/torch required. We assert, over synthetic single-site Mutations whose
`mutated_text` is the FULL file after one edit (exactly what `mutate_text` emits):

  * compose_multi fuses >= 2 DISTINCT sites ACROSS >= 2 files into one MultiMutation carrying a
    per-file {file: mutated_text} map that reflects EVERY edit;
  * single-file order-2 also fuses two same-file, different-line edits;
  * overlapping (same (file,line)) and duplicate sites are NOT fused;
  * materialize / materialize_multi writes EVERY file of a composite to disk;
  * empty input, order<=1, and too-few-sites all yield [] (and compose_multi NEVER raises);
  * order-3 across three files composes;
  * purity: importing multi_mutation never drags in torch/numpy.

Runnable as `python tests/test_multi_mutation.py` (exits non-zero on failure) and
pytest-discoverable (module-level test_* functions).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators.mutations import Mutation  # noqa: E402
from forgeloop.generators.multi_mutation import (  # noqa: E402
    MultiMutation,
    compose_multi,
    materialize_multi,
)


# Two tiny "files", each with a clear per-line single-site edit space.
_A_ORIG = "a = 1\nb = 2\nc = 3\n"
_B_ORIG = "x = 10\ny = 20\nz = 30\n"


def _edit(file: str, original: str, line_idx: int, new_line: str, name: str) -> Mutation:
    """Build a single-site Mutation: full file text with ONE line changed (0-based line_idx)."""
    lines = original.splitlines()
    lines[line_idx] = new_line
    text = "\n".join(lines) + ("\n" if original.endswith("\n") else "")
    return Mutation(name=name, file=file, mutated_text=text,
                    description=f"{file} line {line_idx + 1} -> {new_line!r}")


def test_import_is_pure_stdlib_no_torch():
    """multi_mutation must import with zero ML deps (itertools + Mutation only)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.generators import multi_mutation; "
        "assert 'torch' not in sys.modules, 'multi_mutation import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'multi_mutation import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "multi_mutation import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_cross_file_composite_touches_two_files():
    """A composite fuses one edit in file A + one in file B into a 2-file, 2-site MultiMutation."""
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")   # a.py line 1
    b2 = _edit("b.py", _B_ORIG, 1, "y = 88", "off_by_one")   # b.py line 2
    muts = {"a.py": [a1], "b.py": [b2]}

    out = compose_multi(muts, order=2, originals={"a.py": _A_ORIG, "b.py": _B_ORIG})
    assert out, "expected at least one cross-file composite"
    got = None
    for c in out:
        if c.files_changed == ["a.py", "b.py"]:
            got = c
            break
    assert got is not None, f"expected a composite touching BOTH files, got {[c.files_changed for c in out]}"
    assert got.order == 2
    assert len(got.files_changed) >= 2, "must touch >= 2 files"
    assert len(got.sites) == 2, f"must fuse exactly 2 sites, got {got.sites}"
    # each file's mutated text carries ITS edit and leaves the other lines original
    assert got.mutated_files["a.py"] == a1.mutated_text
    assert got.mutated_files["b.py"] == b2.mutated_text
    assert "a = 99" in got.mutated_files["a.py"] and "b = 2" in got.mutated_files["a.py"]
    assert "y = 88" in got.mutated_files["b.py"] and "x = 10" in got.mutated_files["b.py"]
    print(f"PASS test_cross_file_composite_touches_two_files ({len(out)} composites)")


def test_single_file_order_two_fuses_two_lines():
    """order-2 within ONE file fuses two DIFFERENT-line edits into one file whose both edits land."""
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")   # line 1
    a3 = _edit("a.py", _A_ORIG, 2, "c = 77", "off_by_one")   # line 3
    out = compose_multi({"a.py": [a1, a3]}, order=2, originals={"a.py": _A_ORIG})
    assert out, "expected a single-file order-2 composite"
    c = out[0]
    assert c.files_changed == ["a.py"]
    assert c.order == 2 and len(c.sites) == 2
    fused = c.mutated_files["a.py"]
    # BOTH edits present, the untouched middle line preserved
    assert "a = 99" in fused, fused
    assert "c = 77" in fused, fused
    assert "b = 2" in fused, fused
    assert fused == "a = 99\nb = 2\nc = 77\n"
    print("PASS test_single_file_order_two_fuses_two_lines")


def test_overlapping_same_site_not_fused():
    """Two edits at the SAME (file,line) are never fused within a file (no distinct 2nd site)."""
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")   # line 1
    a1b = _edit("a.py", _A_ORIG, 0, "a = 5", "flip")         # line 1 too (same site)
    out = compose_multi({"a.py": [a1, a1b]}, order=2, originals={"a.py": _A_ORIG})
    assert out == [], f"same-line edits must not fuse into an order-2 composite, got {out}"
    print("PASS test_overlapping_same_site_not_fused")


def test_duplicate_candidates_not_fused():
    """Two candidates with IDENTICAL edits (same footprint + text) collapse — no self-fusion."""
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    a1_dup = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")  # byte-identical
    out = compose_multi({"a.py": [a1, a1_dup]}, order=2, originals={"a.py": _A_ORIG})
    assert out == [], f"duplicate candidates must not fuse, got {out}"
    print("PASS test_duplicate_candidates_not_fused")


def test_materialize_writes_every_file():
    """materialize() (and materialize_multi) writes EVERY file of the composite to disk."""
    a1 = _edit("pkg/a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    b2 = _edit("b.py", _B_ORIG, 1, "y = 88", "off_by_one")
    out = compose_multi({"pkg/a.py": [a1], "b.py": [b2]}, order=2,
                        originals={"pkg/a.py": _A_ORIG, "b.py": _B_ORIG})
    composite = next(c for c in out if c.files_changed == ["b.py", "pkg/a.py"])

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        written = composite.materialize(root)
        assert sorted(written) == ["b.py", "pkg/a.py"], written
        for rel, text in composite.mutated_files.items():
            dest = root / rel
            assert dest.exists(), f"{rel} not materialized"
            assert dest.read_text(encoding="utf-8") == text, rel
        # nested dir created
        assert (root / "pkg" / "a.py").read_text(encoding="utf-8").startswith("a = 99")

    # module-level helper writes the same way
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        materialize_multi(root, {"deep/nested/f.py": "print(1)\n"})
        assert (root / "deep" / "nested" / "f.py").read_text(encoding="utf-8") == "print(1)\n"
    print("PASS test_materialize_writes_every_file")


def test_empty_and_degenerate_inputs_return_empty():
    """Empty input, order<=1, and too-few-sites all yield [] and never raise."""
    assert compose_multi({}, order=2) == []
    assert compose_multi({"a.py": []}, order=2) == []
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    # order<=1 has nothing to compose
    assert compose_multi({"a.py": [a1]}, order=1, originals={"a.py": _A_ORIG}) == []
    assert compose_multi({"a.py": [a1]}, order=0, originals={"a.py": _A_ORIG}) == []
    # only ONE distinct site but order 2 requested -> nothing to fuse
    assert compose_multi({"a.py": [a1]}, order=2, originals={"a.py": _A_ORIG}) == []
    print("PASS test_empty_and_degenerate_inputs_return_empty")


def test_never_raises_on_garbage():
    """compose_multi must NEVER raise, even on malformed inputs."""
    # a Mutation with a shorter body than the recovered original (line-count change) simply
    # doesn't fuse into a same-file order-2 composite; it must not raise.
    weird = Mutation(name="del", file="a.py", mutated_text="a = 1\n", description="d")
    a1 = _edit("a.py", _A_ORIG, 1, "b = 88", "off_by_one")
    # Should not raise; may or may not produce output, but must return a list.
    res = compose_multi({"a.py": [weird, a1]}, order=2, originals={"a.py": _A_ORIG})
    assert isinstance(res, list)
    print("PASS test_never_raises_on_garbage")


def test_max_out_bounds_output():
    """max_out caps the number of composites returned."""
    # 3 distinct sites in a.py -> C(3,2)=3 possible order-2 composites; cap at 1.
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    a2 = _edit("a.py", _A_ORIG, 1, "b = 88", "off_by_one")
    a3 = _edit("a.py", _A_ORIG, 2, "c = 77", "off_by_one")
    full = compose_multi({"a.py": [a1, a2, a3]}, order=2, originals={"a.py": _A_ORIG})
    assert len(full) == 3, f"expected 3 order-2 composites over 3 sites, got {len(full)}"
    capped = compose_multi({"a.py": [a1, a2, a3]}, order=2, max_out=1,
                           originals={"a.py": _A_ORIG})
    assert len(capped) == 1, f"max_out=1 must cap to one, got {len(capped)}"
    print("PASS test_max_out_bounds_output")


def test_order_three_across_three_files():
    """order-3 fuses three DISTINCT sites (here one per file) into a 3-file composite."""
    c_orig = "p = 100\nq = 200\n"
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    b1 = _edit("b.py", _B_ORIG, 0, "x = 11", "off_by_one")
    c1 = _edit("c.py", c_orig, 1, "q = 222", "off_by_one")
    out = compose_multi({"a.py": [a1], "b.py": [b1], "c.py": [c1]}, order=3,
                        originals={"a.py": _A_ORIG, "b.py": _B_ORIG, "c.py": c_orig})
    assert out, "expected an order-3 cross-file composite"
    c = out[0]
    assert c.order == 3
    assert c.files_changed == ["a.py", "b.py", "c.py"]
    assert len(c.sites) == 3
    assert c.mutated_files["a.py"] == a1.mutated_text
    assert c.mutated_files["b.py"] == b1.mutated_text
    assert c.mutated_files["c.py"] == c1.mutated_text
    print("PASS test_order_three_across_three_files")


def test_recovers_original_without_threaded_source():
    """Without `originals`, per-file majority-vote recovery still fuses distinct-site edits.

    Three candidates per file, each mutating a DIFFERENT line, give every line a 2-vote majority
    original — so the recovery yields the true source and cross-file fusion still works.
    """
    a = [_edit("a.py", _A_ORIG, i, f"# edit {i}", "delete_statement") for i in range(3)]
    b = [_edit("b.py", _B_ORIG, i, f"# edit {i}", "delete_statement") for i in range(3)]
    out = compose_multi({"a.py": a, "b.py": b}, order=2)  # NO originals threaded in
    assert out, "expected composites via recovered originals"
    cross = [c for c in out if c.files_changed == ["a.py", "b.py"]]
    assert cross, "expected at least one cross-file composite from recovered originals"
    print(f"PASS test_recovers_original_without_threaded_source ({len(out)} composites)")


def test_to_dict_round_trips_fields():
    """to_dict exposes name/order/files_changed/mutated_files/sites/description."""
    a1 = _edit("a.py", _A_ORIG, 0, "a = 99", "off_by_one")
    b2 = _edit("b.py", _B_ORIG, 1, "y = 88", "off_by_one")
    out = compose_multi({"a.py": [a1], "b.py": [b2]}, order=2,
                        originals={"a.py": _A_ORIG, "b.py": _B_ORIG})
    c = next(x for x in out if x.files_changed == ["a.py", "b.py"])
    d = c.to_dict()
    assert d["name"] == "multi_mutation"
    assert d["order"] == 2
    assert d["files_changed"] == ["a.py", "b.py"]
    assert set(d["mutated_files"]) == {"a.py", "b.py"}
    assert len(d["sites"]) == 2
    assert isinstance(d["description"], str) and d["description"]
    print("PASS test_to_dict_round_trips_fields")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_cross_file_composite_touches_two_files()
    test_single_file_order_two_fuses_two_lines()
    test_overlapping_same_site_not_fused()
    test_duplicate_candidates_not_fused()
    test_materialize_writes_every_file()
    test_empty_and_degenerate_inputs_return_empty()
    test_never_raises_on_garbage()
    test_max_out_bounds_output()
    test_order_three_across_three_files()
    test_recovers_original_without_threaded_source()
    test_to_dict_round_trips_fields()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
