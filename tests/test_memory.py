"""Standalone tests for the repo-memory package (F1).

No tree-sitter, no network, no extra deps: everything exercises the stdlib fallback path.
Runnable as `python tests/test_memory.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.memory.lessons import add_lesson, query  # noqa: E402
from forgeloop.memory.repo_index import index_repo  # noqa: E402
from forgeloop.memory.retrieval import select_relevant  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_REPO = _REPO_ROOT / "examples" / "sample_repo_python"
_RS_REPO = _REPO_ROOT / "examples" / "sample_repo_rust"


class _FakeTask:
    """Minimal stand-in matching the attributes retrieval reads off a Task."""

    def __init__(self, issue_text: str, allowed_paths: list[str]):
        self.issue_text = issue_text
        self.allowed_paths = allowed_paths


def test_index_python_finds_parse():
    index = index_repo(_PY_REPO)
    assert not index.used_tree_sitter, "test must exercise the stdlib fallback"
    hits = index.find_symbol("parse")
    assert "parser.py" in hits, f"expected parse in parser.py, got {hits}"
    syms = index.symbols_for("parser.py")
    assert "parse" in syms, f"symbols_for(parser.py) missing parse: {syms}"


def test_index_rust_finds_parse():
    index = index_repo(_RS_REPO)
    hits = index.find_symbol("parse")
    assert any(h.endswith("lib.rs") for h in hits), f"expected parse in lib.rs, got {hits}"


def test_index_rust_captures_pub_fn_and_use():
    index = index_repo(_RS_REPO)
    libs = [fe for fe in index.files if fe.path.endswith("lib.rs")]
    assert libs, "lib.rs not indexed"
    assert "parse" in libs[0].symbols
    assert libs[0].language == "rust"


def test_select_relevant_ranks_parser_first():
    index = index_repo(_PY_REPO)
    task = _FakeTask(
        issue_text=(
            "parse() raises ValueError on empty input. It should return None for empty "
            "input instead of crashing, while still returning the leading integer otherwise."
        ),
        allowed_paths=["parser.py"],
    )
    ranked = select_relevant(index, task, k=6)
    assert "parser.py" in ranked, f"parser.py not selected: {ranked}"
    assert ranked[0] == "parser.py", f"parser.py should rank first, got {ranked}"


def test_select_relevant_is_deterministic():
    index = index_repo(_PY_REPO)
    task = _FakeTask("parse the leading integer", ["parser.py"])
    a = select_relevant(index, task, k=6)
    b = select_relevant(index, task, k=6)
    assert a == b, f"retrieval not deterministic: {a} != {b}"


def test_lessons_roundtrip_temp_store():
    with tempfile.TemporaryDirectory() as td:
        store = Path(td) / "lessons.jsonl"
        add_lesson(
            "repo",
            "parser.py guards empty input by returning None.",
            repo="sample_repo_python",
            evidence=["test_parser.py passes"],
            confidence=0.9,
            path=store,
        )
        add_lesson(
            "failure",
            "Returning None unconditionally weakens the leading-integer path.",
            repo="sample_repo_python",
            evidence=["attempt 1 rejected"],
            confidence=0.8,
            path=store,
        )
        all_repo = query(scope="repo", path=store)
        assert len(all_repo) == 1, f"expected 1 repo lesson, got {len(all_repo)}"
        assert all_repo[0].confidence == 0.9
        assert all_repo[0].evidence == ["test_parser.py passes"]

        by_contains = query(contains="empty input", path=store)
        assert len(by_contains) == 1 and by_contains[0].scope == "repo"

        by_repo = query(repo="sample_repo_python", path=store)
        assert len(by_repo) == 2, f"expected 2 lessons for repo, got {len(by_repo)}"

        # Missing store -> empty, never raises.
        assert query(path=Path(td) / "nope.jsonl") == []


def _run() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run())
