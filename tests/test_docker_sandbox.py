"""Standalone tests for DockerSandbox — no Docker, no network, no deps required.

We fake every docker invocation by monkeypatching subprocess.run / run_command inside the
docker_sandbox module, then assert the exact `docker run` / `docker exec` / `docker rm` command
shapes (image selection per language, --network none default, -v mount, -w /workspace). We also
assert docker_available() returns False here -> make_sandbox raises the clear install error.

Runnable as `python tests/test_docker_sandbox.py` (exits non-zero on failure) and
pytest-discoverable."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime import docker_sandbox  # noqa: E402
from forgeloop.runtime.command_runner import CmdResult  # noqa: E402
from forgeloop.runtime.sandbox import LocalSandbox, make_sandbox  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402


def _task(language: str = "python", image=None, network=False, sandbox="docker") -> Task:
    return Task(
        task_id="t",
        repo_url="./somewhere",
        language=language,
        sandbox=sandbox,
        verifier=VerifierSpec(image=image, network=network, checks=["true"]),
    )


@dataclass
class _FakeProc:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


def test_image_selection_per_language():
    assert docker_sandbox.image_for(_task("python")) == "python:3.12-slim"
    assert docker_sandbox.image_for(_task("rust")) == "rust:1-slim"
    assert docker_sandbox.image_for(_task("haskell")) == "debian:stable-slim"
    # explicit image wins over the language default
    assert docker_sandbox.image_for(_task("python", image="my/img:1")) == "my/img:1"
    print("PASS test_image_selection_per_language")


def test_docker_run_command_shape(monkeypatch):
    """prepare() must start a detached, auto-removing, network-isolated container with the
    workspace bind-mounted at /workspace and -w /workspace."""
    calls = []

    # Don't touch real git: just record the prepared workspace path.
    monkeypatch.setattr(docker_sandbox.git_ops, "prepare_workspace",
                        lambda src, ws, base, **kw: "deadbeef")

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return _FakeProc(returncode=0, stdout="a1b2c3d4e5f6\n")  # valid 12-hex container id

    monkeypatch.setattr(docker_sandbox.subprocess, "run", fake_run)

    sb = docker_sandbox.DockerSandbox(_task("python"), Path("/tmp/run"))
    base = sb.prepare()
    assert base == "deadbeef"
    assert sb.container_id == "a1b2c3d4e5f6"

    argv = calls[0]
    assert argv[:4] == ["docker", "run", "-d", "--rm"]
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    # -v <host>:/workspace  (host path is normalized to forward slashes for docker)
    v_idx = argv.index("-v")
    assert argv[v_idx + 1].endswith(":/workspace")
    assert "\\" not in argv[v_idx + 1], "host mount must use forward slashes"
    expected_mount = str((Path("/tmp/run") / "workspace").resolve()).replace("\\", "/")
    assert argv[v_idx + 1] == f"{expected_mount}:/workspace"
    # -w /workspace
    w_idx = argv.index("-w")
    assert argv[w_idx + 1] == "/workspace"
    # image then `sleep infinity`
    assert "python:3.12-slim" in argv
    assert argv[-2:] == ["sleep", "infinity"]
    print("PASS test_docker_run_command_shape")


def test_network_opt_in_drops_network_none(monkeypatch):
    monkeypatch.setattr(docker_sandbox.git_ops, "prepare_workspace",
                        lambda src, ws, base, **kw: "x")
    monkeypatch.setattr(docker_sandbox.subprocess, "run",
                        lambda argv, **kw: _FakeProc(stdout="a1b2c3d4e5f6\n"))
    sb = docker_sandbox.DockerSandbox(_task("python", network=True), Path("/tmp/run"))
    sb.prepare()
    argv = sb._docker_run_args()
    assert "--network" not in argv, "network=True must NOT pass --network none"
    print("PASS test_network_opt_in_drops_network_none")


def test_run_uses_docker_exec_and_preserves_command(monkeypatch):
    """run() must shell out to `docker exec <id> sh -lc <command>` but record the ORIGINAL
    command (so verifier classification sees the user's command, not the docker wrapper)."""
    captured = {}

    def fake_run_command(command, cwd, timeout=900, env=None):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["timeout"] = timeout
        return CmdResult(command=command, exit_code=0, stdout="ok", stderr="",
                         duration_s=0.1)

    monkeypatch.setattr(docker_sandbox, "run_command", fake_run_command)

    sb = docker_sandbox.DockerSandbox(_task("python"), Path("/tmp/run"))
    sb.container_id = "abc123"
    res = sb.run("pytest -q", timeout=42)

    sent = captured["command"]
    assert "docker" in sent and "exec" in sent and "abc123" in sent
    assert "sh" in sent and "-lc" in sent and "pytest -q" in sent
    assert captured["timeout"] == 42
    # The CmdResult the verifier sees keeps the user's command, not the docker wrapper.
    assert res.command == "pytest -q"
    assert res.exit_code == 0
    print("PASS test_run_uses_docker_exec_and_preserves_command")


def test_cleanup_removes_container(monkeypatch):
    calls = []
    monkeypatch.setattr(docker_sandbox.subprocess, "run",
                        lambda argv, **kw: calls.append(argv) or _FakeProc())
    sb = docker_sandbox.DockerSandbox(_task("python"), Path("/tmp/run"))
    sb.container_id = "rmme"
    sb.cleanup()
    assert calls[0] == ["docker", "rm", "-f", "rmme"]
    assert sb.container_id == ""
    print("PASS test_cleanup_removes_container")


def test_docker_available_false_when_cli_missing(monkeypatch):
    def boom(*a, **kw):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(docker_sandbox.subprocess, "run", boom)
    assert docker_sandbox.docker_available() is False
    print("PASS test_docker_available_false_when_cli_missing")


def test_prepare_raises_on_empty_container_id(monkeypatch):
    """docker run exiting 0 with empty stdout must fail loudly at prepare(), not later."""
    monkeypatch.setattr(docker_sandbox.git_ops, "prepare_workspace",
                        lambda src, ws, base, **kw: "base")
    monkeypatch.setattr(docker_sandbox.subprocess, "run",
                        lambda argv, **kw: _FakeProc(returncode=0, stdout="   \n"))
    sb = docker_sandbox.DockerSandbox(_task("python"), Path("/tmp/run"))
    try:
        sb.prepare()
    except RuntimeError as exc:
        assert "container id" in str(exc).lower()
        print("PASS test_prepare_raises_on_empty_container_id")
    else:
        raise AssertionError("expected RuntimeError on empty container id")


def test_invalid_sandbox_value_rejected_at_parse():
    """Literal['local','docker'] must reject typos at Task construction time."""
    from pydantic import ValidationError
    try:
        Task(task_id="t", repo_url="./x", sandbox="dcoker")
    except ValidationError:
        print("PASS test_invalid_sandbox_value_rejected_at_parse")
    else:
        raise AssertionError("expected ValidationError for invalid sandbox value")


def test_make_sandbox_docker_raises_clear_error(monkeypatch):
    """When docker is unavailable, make_sandbox(sandbox='docker') must raise a clear
    install-Docker RuntimeError (NOT silently fall back to LocalSandbox)."""
    import forgeloop.runtime.sandbox as sandbox_mod
    monkeypatch.setattr(docker_sandbox, "docker_available", lambda: False)
    try:
        sandbox_mod.make_sandbox(_task("python", sandbox="docker"), Path("/tmp/run"))
    except RuntimeError as exc:
        msg = str(exc).lower()
        assert "docker" in msg and ("install" in msg or "desktop" in msg)
        print("PASS test_make_sandbox_docker_raises_clear_error")
    else:
        raise AssertionError("expected RuntimeError when docker is unavailable")


def test_make_sandbox_local_still_returns_local():
    sb = make_sandbox(_task("python", sandbox="local"), Path("/tmp/run"))
    assert isinstance(sb, LocalSandbox)
    assert sb.is_isolated is False
    print("PASS test_make_sandbox_local_still_returns_local")


# --- tiny monkeypatch shim so this runs without pytest -----------------------

class _MP:
    """Minimal monkeypatch: records setattr targets and restores them on undo()."""

    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None):
        # support setattr(obj, "name", value)
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        for target, name, old in reversed(self._undo):
            setattr(target, name, old)
        self._undo.clear()


def main() -> int:
    test_image_selection_per_language()
    test_make_sandbox_local_still_returns_local()
    test_invalid_sandbox_value_rejected_at_parse()

    for fn in (
        test_docker_run_command_shape,
        test_network_opt_in_drops_network_none,
        test_run_uses_docker_exec_and_preserves_command,
        test_cleanup_removes_container,
        test_docker_available_false_when_cli_missing,
        test_prepare_raises_on_empty_container_id,
        test_make_sandbox_docker_raises_clear_error,
    ):
        mp = _MP()
        try:
            fn(mp)
        finally:
            mp.undo()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
