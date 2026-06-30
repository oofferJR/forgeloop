"""Standalone tests for SWE-bench / GitHub ingestion (no network, no gh, no pytest).

We load the hand-written fixture and assert the mapping into `Task` is faithful:
repo_url, base_commit, issue_text, language, sandbox, and verifier.checks. We also
monkeypatch the GitHub transports so the live path is exercised entirely offline.

Runnable as `python tests/test_ingest.py` (exits non-zero on failure) and
pytest-discoverable (test_* functions).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.ingest import github as gh_mod  # noqa: E402
from forgeloop.ingest.swebench import (  # noqa: E402
    load_swebench_file,
    task_from_swebench_instance,
)
from forgeloop.schemas.task import Task  # noqa: E402

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "swebench_sample.json"


def test_swebench_single_instance_mapping():
    inst = {
        "instance_id": "acme__widgets-101",
        "repo": "acme/widgets",
        "base_commit": "0123456789abcdef0123456789abcdef01234567",
        "problem_statement": "parse_color() raises KeyError on unknown names.",
        "FAIL_TO_PASS": ["tests/test_color.py::test_unknown_returns_none"],
        "PASS_TO_PASS": ["tests/test_color.py::test_known_red"],
        "environment_setup_commit": "fedcba9876543210fedcba9876543210fedcba98",
        "version": "1.4",
    }
    task = task_from_swebench_instance(inst)
    assert isinstance(task, Task)
    assert task.task_id == "acme__widgets-101", task.task_id
    assert task.repo_url == "https://github.com/acme/widgets", task.repo_url
    assert task.base_commit == "0123456789abcdef0123456789abcdef01234567", task.base_commit
    assert task.language == "python", task.language
    assert task.sandbox == "docker", task.sandbox  # untrusted real repo
    assert "parse_color()" in task.issue_text
    # optional metadata surfaced into the issue text
    assert "environment_setup_commit:" in task.issue_text
    assert "version: 1.4" in task.issue_text

    assert len(task.verifier.checks) == 1, task.verifier.checks
    chk = task.verifier.checks[0]
    assert chk.startswith("python -m pytest"), chk
    # both directives appear in the invocation (union of FAIL_TO_PASS + PASS_TO_PASS)
    assert "tests/test_color.py::test_unknown_returns_none" in chk
    assert "tests/test_color.py::test_known_red" in chk
    print("PASS test_swebench_single_instance_mapping")


def test_swebench_handles_json_encoded_test_fields():
    """Some dumps store FAIL_TO_PASS / PASS_TO_PASS as a JSON-encoded string."""
    inst = {
        "instance_id": "x__y-1",
        "repo": "x/y",
        "base_commit": "deadbeef",
        "problem_statement": "boom",
        "FAIL_TO_PASS": "[\"t.py::a\"]",
        "PASS_TO_PASS": "[\"t.py::b\"]",
    }
    task = task_from_swebench_instance(inst)
    chk = task.verifier.checks[0]
    assert "t.py::a" in chk and "t.py::b" in chk, chk
    print("PASS test_swebench_handles_json_encoded_test_fields")


def test_swebench_missing_repo_raises():
    try:
        task_from_swebench_instance({"instance_id": "z", "problem_statement": "p"})
    except ValueError:
        print("PASS test_swebench_missing_repo_raises")
        return
    raise AssertionError("expected ValueError for an instance missing 'repo'")


def test_load_swebench_file_returns_expected_count():
    tasks = load_swebench_file(_FIXTURE)
    assert len(tasks) == 2, f"expected 2 tasks from fixture, got {len(tasks)}"
    ids = {t.task_id for t in tasks}
    assert ids == {"acme__widgets-101", "acme__widgets-102"}, ids
    for t in tasks:
        assert t.repo_url == "https://github.com/acme/widgets", t.repo_url
        assert t.verifier.checks and t.verifier.checks[0].startswith("python -m pytest")
    print(f"PASS test_load_swebench_file_returns_expected_count ({len(tasks)} tasks)")


def test_load_swebench_file_jsonl(tmp_path_factory=None):
    """JSONL form (one instance per line) loads too."""
    import tempfile

    lines = (
        '{"instance_id": "a__b-1", "repo": "a/b", "base_commit": "c0", '
        '"problem_statement": "p1", "FAIL_TO_PASS": ["t::x"], "PASS_TO_PASS": []}\n'
        '{"instance_id": "a__b-2", "repo": "a/b", "base_commit": "c1", '
        '"problem_statement": "p2", "FAIL_TO_PASS": ["t::y"], "PASS_TO_PASS": []}\n'
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "inst.jsonl"
        p.write_text(lines, encoding="utf-8")
        tasks = load_swebench_file(p)
    assert len(tasks) == 2, len(tasks)
    assert {t.task_id for t in tasks} == {"a__b-1", "a__b-2"}
    print("PASS test_load_swebench_file_jsonl")


def test_load_swebench_file_jsonl_skips_invalid_lines():
    """A malformed JSONL line is skipped, not fatal — valid records still load."""
    import tempfile

    lines = (
        '{"instance_id": "a__b-1", "repo": "a/b", "base_commit": "c0", '
        '"problem_statement": "p1", "FAIL_TO_PASS": ["t::x"], "PASS_TO_PASS": []}\n'
        'this is not json {{{\n'  # malformed line -> skipped, no crash
        '{"instance_id": "a__b-2", "repo": "a/b", "base_commit": "c1", '
        '"problem_statement": "p2", "FAIL_TO_PASS": ["t::y"], "PASS_TO_PASS": []}\n'
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "inst.jsonl"
        p.write_text(lines, encoding="utf-8")
        tasks = load_swebench_file(p)
    assert len(tasks) == 2, len(tasks)
    assert {t.task_id for t in tasks} == {"a__b-1", "a__b-2"}
    print("PASS test_load_swebench_file_jsonl_skips_invalid_lines")


def test_github_issue_mapping_offline(monkeypatch=None):
    """Exercise task_from_github_issue with both transports stubbed (no network/gh)."""
    # Force the gh path off and stub the REST transport.
    orig_have = gh_mod._have_gh
    orig_issue = gh_mod._rest_issue
    orig_head = gh_mod._rest_default_branch_head
    try:
        gh_mod._have_gh = lambda: False
        gh_mod._rest_issue = lambda repo, n: ("Crash on empty", "Body text here")
        gh_mod._rest_default_branch_head = lambda repo: "a" * 40
        task = gh_mod.task_from_github_issue("acme/widgets", 7,
                                             checks=["python -m pytest -rA"])
    finally:
        gh_mod._have_gh = orig_have
        gh_mod._rest_issue = orig_issue
        gh_mod._rest_default_branch_head = orig_head

    assert task.task_id == "gh-acme__widgets-7", task.task_id
    assert task.repo_url == "https://github.com/acme/widgets", task.repo_url
    assert task.base_commit == "a" * 40, task.base_commit
    assert task.issue_text.startswith("Crash on empty"), task.issue_text
    assert "Body text here" in task.issue_text
    assert task.verifier.checks == ["python -m pytest -rA"], task.verifier.checks
    assert task.sandbox == "docker", task.sandbox
    print("PASS test_github_issue_mapping_offline")


def test_github_no_transport_raises():
    """No gh and a failing REST fetch -> a clear RuntimeError, not a traceback."""
    orig_have = gh_mod._have_gh
    orig_issue = gh_mod._rest_issue

    def _boom(repo, n):
        raise RuntimeError("network error reaching GitHub API")

    try:
        gh_mod._have_gh = lambda: False
        gh_mod._rest_issue = _boom
        gh_mod.task_from_github_issue("acme/widgets", 7)
    except RuntimeError as e:
        assert "could not fetch issue" in str(e), str(e)
        print("PASS test_github_no_transport_raises")
        return
    finally:
        gh_mod._have_gh = orig_have
        gh_mod._rest_issue = orig_issue
    raise AssertionError("expected RuntimeError when no transport is available")


def main() -> int:
    test_swebench_single_instance_mapping()
    test_swebench_handles_json_encoded_test_fields()
    test_swebench_missing_repo_raises()
    test_load_swebench_file_returns_expected_count()
    test_load_swebench_file_jsonl()
    test_load_swebench_file_jsonl_skips_invalid_lines()
    test_github_issue_mapping_offline()
    test_github_no_transport_raises()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
