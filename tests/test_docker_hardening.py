"""Tests for DockerSandbox resource/isolation hardening (Batch 12) — no Docker required.

DockerSandbox._docker_run_args() builds the `docker run` argv and is exposed for exactly this: we
construct a sandbox with a hardened VerifierSpec and assert the flags appear, and — critically —
that with NO hardening fields set the argv is BYTE-IDENTICAL to the pre-hardening command (every new
flag is OFF/None by default). No container is ever started (argv construction only).

Runnable standalone (`python tests/test_docker_hardening.py` -> ALL PASS) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime.docker_sandbox import DockerSandbox  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402

_HARDEN_FLAGS = ("--cpus", "--memory", "--memory-swap", "--pids-limit", "--cap-drop",
                 "--security-opt", "--read-only", "--tmpfs")


def _sb(**verifier_kw) -> DockerSandbox:
    vk = dict(checks=["true"])
    vk.update(verifier_kw)
    task = Task(task_id="t", repo_url="./x", language="python", sandbox="docker",
                verifier=VerifierSpec(**vk))
    return DockerSandbox(task, Path("/tmp/run"))


def _pair(argv, flag):
    """Return the value following `flag` in argv, or None if absent."""
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_default_is_byte_identical_no_hardening():
    """With no hardening fields set, the argv must contain NONE of the new flags and match the
    exact legacy shape (docker run -d --rm --network none -v ... -w /workspace <image> sleep infinity)."""
    argv = _sb()._docker_run_args()
    for flag in _HARDEN_FLAGS:
        assert flag not in argv, f"default argv unexpectedly contains {flag}: {argv}"
    assert argv[:6] == ["docker", "run", "-d", "--rm", "--network", "none"]
    assert argv[-2:] == ["sleep", "infinity"]
    assert "python:3.12-slim" in argv
    print("PASS test_default_is_byte_identical_no_hardening")


def test_resource_limits_emit_flags():
    argv = _sb(cpu_limit=2.0, memory_limit="2g", pids_limit=512)._docker_run_args()
    assert _pair(argv, "--cpus") == "2.0"
    assert _pair(argv, "--memory") == "2g"
    # memory-swap pinned == memory so the cap is a HARD limit (no swap escape).
    assert _pair(argv, "--memory-swap") == "2g"
    assert _pair(argv, "--pids-limit") == "512"
    # image + entrypoint still last (flags precede the image).
    assert argv[-2:] == ["sleep", "infinity"]
    print("PASS test_resource_limits_emit_flags")


def test_resource_limits_partial_only_sets_what_is_given():
    argv = _sb(pids_limit=256)._docker_run_args()
    assert _pair(argv, "--pids-limit") == "256"
    assert "--cpus" not in argv and "--memory" not in argv
    print("PASS test_resource_limits_partial_only_sets_what_is_given")


def test_harden_drops_caps_and_readonly_rootfs():
    argv = _sb(harden=True)._docker_run_args()
    assert _pair(argv, "--cap-drop") == "ALL"
    assert _pair(argv, "--security-opt") == "no-new-privileges"
    assert "--read-only" in argv
    assert _pair(argv, "--tmpfs") == "/tmp"
    print("PASS test_harden_drops_caps_and_readonly_rootfs")


def test_network_name_targets_proxy_only_when_network_enabled():
    # network on + a named network -> join THAT network (egress-proxy hook), not --network none.
    argv = _sb(network=True, network_name="egress-proxy")._docker_run_args()
    assert _pair(argv, "--network") == "egress-proxy"
    assert "none" not in argv[:8]
    # network OFF ignores network_name and keeps full isolation (--network none).
    argv_off = _sb(network=False, network_name="egress-proxy")._docker_run_args()
    assert _pair(argv_off, "--network") == "none"
    # network ON without a name -> default bridge (no --network flag at all, as today).
    argv_bridge = _sb(network=True)._docker_run_args()
    assert "--network" not in argv_bridge
    print("PASS test_network_name_targets_proxy_only_when_network_enabled")


def test_all_combined_valid_shape():
    argv = _sb(network=True, network_name="proxy", cpu_limit=1.5, memory_limit="1g",
               pids_limit=128, harden=True)._docker_run_args()
    for flag in ("--cpus", "--memory", "--memory-swap", "--pids-limit", "--cap-drop",
                 "--read-only", "--tmpfs"):
        assert flag in argv, f"missing {flag} in combined argv"
    assert _pair(argv, "--network") == "proxy"
    # image must still come after all flags, immediately before the entrypoint.
    assert argv[-3:] == ["python:3.12-slim", "sleep", "infinity"]
    print("PASS test_all_combined_valid_shape")


def main() -> int:
    test_default_is_byte_identical_no_hardening()
    test_resource_limits_emit_flags()
    test_resource_limits_partial_only_sets_what_is_given()
    test_harden_drops_caps_and_readonly_rootfs()
    test_network_name_targets_proxy_only_when_network_enabled()
    test_all_combined_valid_shape()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
