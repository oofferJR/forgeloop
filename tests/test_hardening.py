"""Batch-3 F4 hardening tests: off-by-one skip-zero, Docker timeouts + container-id validation,
SWE-bench skip-counter. No Docker, network, or extra deps required."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.generators import mutations  # noqa: E402
from forgeloop.ingest.swebench import load_swebench_file_with_stats  # noqa: E402
from forgeloop.runtime import docker_sandbox as ds  # noqa: E402
from forgeloop.schemas.task import Task  # noqa: E402


def test_off_by_one_skip_zero_toggle():
    # default: 0 IS mutated — arr[0] -> arr[1] is a legit off-by-one, and the generator's
    # verify step filters useless ones, so the default keeps 0.
    default_descs = [m.description for m in mutations.off_by_one("i = a[0]\n", "f.py")]
    assert any("`0` -> `1`" in d for d in default_descs), default_descs

    # opt-in: skip 0 at the mutation stage
    mutations.OFF_BY_ONE_SKIP_ZERO = True
    try:
        descs = [m.description for m in mutations.off_by_one("x = 0\ny = 3\n", "f.py")]
        assert not any("`0`" in d for d in descs), f"0 should be skipped: {descs}"
        assert any("`3` -> `4`" in d for d in descs), descs
        assert any("`3` -> `2`" in d for d in descs), descs
    finally:
        mutations.OFF_BY_ONE_SKIP_ZERO = False
    print("PASS test_off_by_one_skip_zero_toggle")


def test_valid_container_id():
    assert ds._valid_container_id("a" * 64)
    assert ds._valid_container_id("0123456789ab")
    assert not ds._valid_container_id("")
    assert not ds._valid_container_id("not a hex id")
    assert not ds._valid_container_id("XYZ123")          # uppercase / non-hex
    assert not ds._valid_container_id("abc")             # too short
    print("PASS test_valid_container_id")


def test_docker_run_and_rm_use_timeouts():
    """prepare() + cleanup() must pass a timeout to every docker subprocess call (no hangs)."""
    calls = []
    orig_run = subprocess.run

    def fake_run(args, **kwargs):
        calls.append((list(args), dict(kwargs)))

        class _P:
            returncode = 0
            stdout = "a" * 64   # a valid-looking container id
            stderr = ""

        return _P()

    orig_prepare_ws = ds.git_ops.prepare_workspace
    subprocess.run = fake_run
    ds.git_ops.prepare_workspace = lambda *a, **k: "deadbeefcafe"
    try:
        task = Task(task_id="t", repo_url="x", language="python", sandbox="docker",
                    verifier={"checks": ["true"]})
        sb = ds.DockerSandbox(task, ROOT / "runs" / "_hardening_tmp")
        assert sb.prepare() == "deadbeefcafe"
        assert sb.container_id == "a" * 64
        sb.cleanup()
    finally:
        subprocess.run = orig_run
        ds.git_ops.prepare_workspace = orig_prepare_ws

    docker_calls = [(a, k) for (a, k) in calls if a and a[0] == "docker"]
    assert docker_calls, "expected docker subprocess calls to be captured"
    assert all("timeout" in k for (a, k) in docker_calls), \
        f"every docker call must set a timeout: {[(a[:2], list(k)) for a, k in docker_calls]}"
    # both the run (start) and the rm (teardown) must have happened
    verbs = {a[1] for (a, k) in docker_calls if len(a) > 1}
    assert {"run", "rm"} <= verbs, verbs
    print("PASS test_docker_run_and_rm_use_timeouts")


def test_docker_rejects_invalid_container_id():
    """A malformed `docker run` stdout must fail loudly in prepare(), not silently later."""
    orig_run = subprocess.run
    orig_prepare_ws = ds.git_ops.prepare_workspace

    def fake_run(args, **kwargs):
        class _P:
            returncode = 0
            stdout = "Error response from daemon: blah"   # not a container id
            stderr = ""
        return _P()

    subprocess.run = fake_run
    ds.git_ops.prepare_workspace = lambda *a, **k: "deadbeefcafe"
    try:
        task = Task(task_id="t", repo_url="x", language="python", sandbox="docker",
                    verifier={"checks": ["true"]})
        sb = ds.DockerSandbox(task, ROOT / "runs" / "_hardening_tmp2")
        raised = False
        try:
            sb.prepare()
        except RuntimeError as e:
            raised = "valid container id" in str(e)
        assert raised, "prepare() must raise a clear error on an invalid container id"
    finally:
        subprocess.run = orig_run
        ds.git_ops.prepare_workspace = orig_prepare_ws
    print("PASS test_docker_rejects_invalid_container_id")


def test_swebench_skip_counter():
    content = (
        '{"repo":"a/b","base_commit":"c","problem_statement":"p"}\n'
        'THIS LINE IS NOT JSON\n'
        '{"repo":"d/e","base_commit":"f","problem_statement":"q"}\n'
        '"a bare json string, not an object"\n'
    )
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.write(fd, content.encode("utf-8"))
    os.close(fd)
    try:
        tasks, skipped = load_swebench_file_with_stats(path)
        assert len(tasks) == 2, f"expected 2 tasks, got {len(tasks)}"
        assert skipped == 2, f"expected 2 skipped (bad line + bare string), got {skipped}"
    finally:
        os.unlink(path)
    print("PASS test_swebench_skip_counter")


def main() -> int:
    test_off_by_one_skip_zero_toggle()
    test_valid_container_id()
    test_docker_run_and_rm_use_timeouts()
    test_docker_rejects_invalid_container_id()
    test_swebench_skip_counter()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
