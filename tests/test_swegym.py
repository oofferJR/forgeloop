"""Standalone tests for SWE-Gym / R2E-Gym / SWE-smith ingestion (no network, no datasets).

We load the hand-written fixture via `load_swegym_file` and assert the mapping into `Task`
is faithful AND that the corpus-specific improvement works: a per-instance docker image on a
row lands on `task.verifier.image`. We also unit-test `_normalize_instance` directly on the
R2E-Gym-shaped row, where the problem statement hides under an alias and FAIL_TO_PASS arrives
as a JSON-encoded string.

Everything here is offline: no `datasets` import, no network, no model download. We only
exercise pure dict -> Task mapping and field normalization.

Runnable as `python tests/test_swegym.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.ingest.swegym import (  # noqa: E402
    _normalize_instance,
    load_swegym_file,
    task_from_swegym_instance,
)
from forgeloop.schemas.task import Task  # noqa: E402

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "swegym_sample.json"


def test_load_swegym_file_returns_two_tasks():
    tasks = load_swegym_file(_FIXTURE)
    assert len(tasks) == 2, f"expected 2 tasks from fixture, got {len(tasks)}"
    for t in tasks:
        assert isinstance(t, Task)
    print(f"PASS test_load_swegym_file_returns_two_tasks ({len(tasks)} tasks)")


def test_swegym_row_maps_repo_commit_and_image():
    """The plain SWE-Gym row: github URL, base_commit preserved, docker sandbox, and the
    per-instance image carried onto the verifier."""
    tasks = load_swegym_file(_FIXTURE)
    by_id = {t.task_id: t for t in tasks}
    t = by_id["acme__widgets-201"]

    assert t.repo_url == "https://github.com/acme/widgets", t.repo_url
    assert t.base_commit == "1111111111111111111111111111111111111111", t.base_commit
    assert t.sandbox == "docker", t.sandbox  # untrusted real repo -> isolate

    # checks are a python -m pytest invocation built from FAIL_TO_PASS + PASS_TO_PASS
    assert len(t.verifier.checks) == 1, t.verifier.checks
    chk = t.verifier.checks[0]
    assert chk.startswith("python -m pytest"), chk
    assert "tests/test_render.py::test_alpha_preserved" in chk
    assert "tests/test_render.py::test_opaque_blend" in chk
    assert "tests/test_render.py::test_clamp" in chk

    # the improvement over plain swebench ingest: the per-instance image is set
    assert t.verifier.image == "swegym/sweb.eval.x86_64.acme__widgets-201:latest", t.verifier.image
    print("PASS test_swegym_row_maps_repo_commit_and_image")


def test_r2e_gym_row_normalizes_and_carries_image():
    """The R2E-Gym-shaped row uses `id`, `problem`, lowercase test fields (JSON-encoded
    strings) and `docker_image`. It must still map through end to end."""
    tasks = load_swegym_file(_FIXTURE, source="r2e-gym")
    by_id = {t.task_id: t for t in tasks}
    assert "r2e__gizmos-7" in by_id, sorted(by_id)
    t = by_id["r2e__gizmos-7"]

    assert t.repo_url == "https://github.com/r2e/gizmos", t.repo_url
    assert t.base_commit == "2222222222222222222222222222222222222222", t.base_commit
    assert t.sandbox == "docker", t.sandbox
    assert "parse_config()" in t.issue_text, t.issue_text

    chk = t.verifier.checks[0]
    assert "tests/test_config.py::test_empty_header_is_default" in chk, chk
    assert "tests/test_config.py::test_named_section" in chk, chk

    assert t.verifier.image == "r2egym/r2e.eval.r2e__gizmos-7:latest", t.verifier.image
    print("PASS test_r2e_gym_row_normalizes_and_carries_image")


def test_normalize_instance_r2e_aliases():
    """Direct unit assertion on `_normalize_instance` for the R2E-Gym-shaped row:
    `id` -> instance_id, `problem` -> problem_statement, lowercase + JSON-string test fields
    carried under the canonical keys, and the docker image surfaced under "image"."""
    row = {
        "id": "r2e__gizmos-7",
        "repo": "r2e/gizmos",
        "base_commit": "2" * 40,
        "problem": "parse_config() raises on an empty section header.",
        "fail_to_pass": "[\"tests/test_config.py::test_empty_header_is_default\"]",
        "pass_to_pass": "[\"tests/test_config.py::test_named_section\"]",
        "docker_image": "r2egym/r2e.eval.r2e__gizmos-7:latest",
    }
    norm = _normalize_instance(row, source="r2e-gym")

    assert norm["instance_id"] == "r2e__gizmos-7", norm.get("instance_id")
    # problem alias maps through to the canonical problem_statement
    assert norm["problem_statement"] == "parse_config() raises on an empty section header."
    # lowercase test-field aliases map to canonical UPPER keys (still JSON-encoded strings;
    # the swebench mapper decodes them downstream)
    assert norm["FAIL_TO_PASS"] == "[\"tests/test_config.py::test_empty_header_is_default\"]"
    assert norm["PASS_TO_PASS"] == "[\"tests/test_config.py::test_named_section\"]"
    # docker image surfaced under the stable "image" key
    assert norm["image"] == "r2egym/r2e.eval.r2e__gizmos-7:latest"

    # and the FAIL_TO_PASS JSON-string actually decodes when built into a Task
    task = task_from_swegym_instance(row, source="r2e-gym")
    assert "tests/test_config.py::test_empty_header_is_default" in task.verifier.checks[0]
    print("PASS test_normalize_instance_r2e_aliases")


def test_no_image_leaves_verifier_image_none():
    """A row without any image key must leave verifier.image unset (None), not crash."""
    row = {
        "instance_id": "x__y-1",
        "repo": "x/y",
        "base_commit": "c0",
        "problem_statement": "boom",
        "FAIL_TO_PASS": ["t::a"],
        "PASS_TO_PASS": [],
    }
    task = task_from_swegym_instance(row)
    assert task.verifier.image is None, task.verifier.image
    assert task.sandbox == "docker", task.sandbox
    print("PASS test_no_image_leaves_verifier_image_none")


def main() -> int:
    test_load_swegym_file_returns_two_tasks()
    test_swegym_row_maps_repo_commit_and_image()
    test_r2e_gym_row_normalizes_and_carries_image()
    test_normalize_instance_r2e_aliases()
    test_no_image_leaves_verifier_image_none()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
