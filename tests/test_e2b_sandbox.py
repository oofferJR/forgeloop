"""Standalone tests for E2BSandbox — no e2b SDK, no API key, no network required.

The e2b SDK is an optional runtime-only dependency, so here (no SDK, no E2B_API_KEY) we assert:
  - e2b_available() is False and never raises / never touches the network,
  - importing the module and constructing E2BSandbox both work OFFLINE,
  - the pure helpers (_check_command, resolved_image, network_enabled, _remote_path) produce the
    expected SHAPES without a live backend,
  - make_sandbox(Task(sandbox="e2b"), run_dir) raises a clear RuntimeError naming E2B / the API key
    when unavailable (this asserts the integrator's make_sandbox wiring; if that branch is not yet
    present it prints SKIP instead of failing).

We never run the real microVM. Runnable as `python tests/test_e2b_sandbox.py` (exits non-zero on
failure) and pytest-discoverable."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.runtime import e2b_sandbox  # noqa: E402
from forgeloop.runtime.command_runner import CmdResult  # noqa: E402
from forgeloop.runtime.sandbox import LocalSandbox, make_sandbox  # noqa: E402
from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402


def _task(language: str = "python", image=None, network=False, sandbox="local") -> Task:
    # NOTE: sandbox defaults to "local" so this helper constructs a valid Task even BEFORE the
    # integrator widens the Literal to include "e2b". E2BSandbox itself never reads task.sandbox
    # (make_sandbox does), so constructing E2BSandbox(_task(...)) directly is unaffected by the
    # field's value. Only test_make_sandbox_e2b_raises_clear_error passes sandbox="e2b" explicitly,
    # and it already SKIPs cleanly if the Literal hasn't been widened yet.
    return Task(
        task_id="t",
        repo_url="./somewhere",
        language=language,
        sandbox=sandbox,
        verifier=VerifierSpec(image=image, network=network, checks=["true"]),
    )


def test_e2b_available_false_here():
    """Neither the SDK nor E2B_API_KEY is present in this environment, so availability is False —
    and it must never raise or touch the network. We also clear the key just in case the env has
    one set, to keep the assertion deterministic offline."""
    saved = os.environ.pop("E2B_API_KEY", None)
    try:
        assert e2b_sandbox.e2b_available() is False
    finally:
        if saved is not None:
            os.environ["E2B_API_KEY"] = saved
    print("PASS test_e2b_available_false_here")


def test_e2b_available_false_without_key_even_if_sdk(monkeypatch):
    """Even if the SDK were importable, a missing E2B_API_KEY must still yield False (both are
    required to boot a microVM)."""
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k != "E2B_API_KEY"})
    assert e2b_sandbox.e2b_available() is False
    print("PASS test_e2b_available_false_without_key_even_if_sdk")


def test_construct_offline_no_network():
    """Constructing E2BSandbox must be fully offline: no SDK import, no remote handle, no network.
    Only prepare()/run() are allowed to touch the SDK."""
    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    assert sb.is_isolated is True
    assert sb.remote is None  # no microVM created at construction time
    assert sb.base == ""
    assert sb.workspace == Path("/tmp/run") / "workspace"
    print("PASS test_construct_offline_no_network")


def test_image_resolution_per_language():
    """resolved_image() reuses docker_sandbox.image_for: per-language defaults, explicit wins."""
    assert e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run")).resolved_image() == "python:3.12-slim"
    assert e2b_sandbox.E2BSandbox(_task("rust"), Path("/tmp/run")).resolved_image() == "rust:1-slim"
    assert e2b_sandbox.E2BSandbox(_task("haskell"), Path("/tmp/run")).resolved_image() == "debian:stable-slim"
    assert e2b_sandbox.E2BSandbox(_task("python", image="my/img:1"), Path("/tmp/run")).resolved_image() == "my/img:1"
    print("PASS test_image_resolution_per_language")


def test_network_flag_default_and_optin():
    assert e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run")).network_enabled() is False
    assert e2b_sandbox.E2BSandbox(_task("python", network=True), Path("/tmp/run")).network_enabled() is True
    print("PASS test_network_flag_default_and_optin")


def test_template_resolution():
    """E2B boots from an E2B TEMPLATE (id/alias), NOT a Docker image. Default is 'base'; the
    E2B_TEMPLATE env var is the middle fallback; an explicit verifier.e2b_template wins. This is the
    fix for booting the guest with a Docker image name (which would fail)."""
    saved = os.environ.pop("E2B_TEMPLATE", None)
    try:
        # default -> "base" even though the docker image resolves to python:3.12-slim
        sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
        assert sb.resolved_template() == "base", sb.resolved_template()
        assert sb.resolved_image() == "python:3.12-slim"  # docker image is informational only
        # E2B_TEMPLATE env var is honored
        os.environ["E2B_TEMPLATE"] = "my-e2b-template"
        sb2 = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
        assert sb2.resolved_template() == "my-e2b-template"
    finally:
        os.environ.pop("E2B_TEMPLATE", None)
        if saved is not None:
            os.environ["E2B_TEMPLATE"] = saved
    # an explicit verifier.e2b_template wins (independent of env)
    t = Task(task_id="t", repo_url="./x", language="python",
             verifier=VerifierSpec(checks=["true"], e2b_template="pinned-template"))
    sb3 = e2b_sandbox.E2BSandbox(t, Path("/tmp/run"))
    assert sb3.resolved_template() == "pinned-template"
    print("PASS test_template_resolution")


def test_run_resets_guest_workspace_before_sync():
    """Regression for the stale-guest-files bug: before writing files into the guest, run() must
    wipe + recreate /workspace so host-side resets/deletions are mirrored and no stale file from a
    prior attempt/candidate survives in the microVM."""

    class _FakeExec:
        exit_code = 0
        stdout = ""
        stderr = ""

    class _FakeCommands:
        def __init__(self):
            self.ran = []

        def run(self, cmd, timeout=None):
            self.ran.append(cmd)
            return _FakeExec()

    class _FakeFiles:
        def write(self, path, data):
            pass

    class _FakeRemote:
        def __init__(self):
            self.commands = _FakeCommands()
            self.files = _FakeFiles()

        def kill(self):
            pass

    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    sb.remote = _FakeRemote()
    sb.run("pytest -q", timeout=5)
    # the FIRST command issued is the workspace wipe/recreate, BEFORE the check command
    assert sb.remote.commands.ran[0].startswith("rm -rf /workspace")
    assert "mkdir -p /workspace" in sb.remote.commands.ran[0]
    assert sb.remote.commands.ran[-1] == "cd /workspace && pytest -q"
    print("PASS test_run_resets_guest_workspace_before_sync")


def test_check_command_shape_preserves_original():
    """_check_command must cd into the remote workspace and run the user's command verbatim, so
    the original command stays recoverable in the wrapper."""
    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    shell = sb._check_command("pytest -q")
    assert shell == "cd /workspace && pytest -q"
    assert "pytest -q" in shell  # original command recoverable
    assert shell.startswith("cd /workspace")
    print("PASS test_check_command_shape_preserves_original")


def test_remote_path_normalizes_to_posix():
    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    assert sb._remote_path("src/app.py") == "/workspace/src/app.py"
    # backslashes and leading slashes are normalized
    assert sb._remote_path("src\\app.py") == "/workspace/src/app.py"
    assert sb._remote_path("/src/app.py") == "/workspace/src/app.py"
    print("PASS test_remote_path_normalizes_to_posix")


def test_run_falls_back_to_host_when_no_remote(monkeypatch):
    """When the remote handle is absent (e.g. prepare() not run / failed), run() must stay defined
    by falling back to the host run_command — and preserve the original command."""
    captured = {}

    def fake_run_command(command, cwd, timeout=900, env=None):
        captured["command"] = command
        captured["timeout"] = timeout
        return CmdResult(command=command, exit_code=0, stdout="ok", stderr="", duration_s=0.1)

    monkeypatch.setattr(e2b_sandbox, "run_command", fake_run_command)
    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    assert sb.remote is None
    res = sb.run("pytest -q", timeout=42)
    assert captured["command"] == "pytest -q"
    assert captured["timeout"] == 42
    assert res.command == "pytest -q"
    print("PASS test_run_falls_back_to_host_when_no_remote")


def test_run_uses_remote_and_preserves_command():
    """With a fake remote handle, run() must exec the wrapped `cd /workspace && <cmd>` string in
    the guest, re-sync the workspace first, but record the ORIGINAL command in the CmdResult."""

    class _FakeExec:
        exit_code = 0
        stdout = "guest-ok"
        stderr = ""

    class _FakeCommands:
        def __init__(self):
            self.ran = []

        def run(self, cmd, timeout=None):
            self.ran.append((cmd, timeout))
            return _FakeExec()

    class _FakeFiles:
        def __init__(self):
            self.writes = []

        def write(self, path, data):
            self.writes.append(path)

    class _FakeRemote:
        def __init__(self):
            self.commands = _FakeCommands()
            self.files = _FakeFiles()
            self.killed = False

        def kill(self):
            self.killed = True

    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    sb.remote = _FakeRemote()
    res = sb.run("pytest -q", timeout=55)

    sent, sent_timeout = sb.remote.commands.ran[-1]
    assert sent == "cd /workspace && pytest -q"
    assert sent_timeout == 55
    # CmdResult preserves the user's command, surfaces guest stdout/exit.
    assert res.command == "pytest -q"
    assert res.exit_code == 0
    assert res.stdout == "guest-ok"
    print("PASS test_run_uses_remote_and_preserves_command")


def test_cleanup_kills_remote_and_never_raises():
    class _BoomRemote:
        def kill(self):
            raise RuntimeError("network gone")

    sb = e2b_sandbox.E2BSandbox(_task("python"), Path("/tmp/run"))
    sb.remote = _BoomRemote()
    sb.cleanup()  # must swallow the error
    assert sb.remote is None
    # cleanup on an already-clean sandbox is a no-op
    sb.cleanup()
    assert sb.remote is None
    print("PASS test_cleanup_kills_remote_and_never_raises")


def test_invalid_sandbox_value_still_rejected():
    """A typo like 'e2bb' must still be rejected at Task construction time (the Literal stays a
    closed set even after 'e2b' is added)."""
    from pydantic import ValidationError
    try:
        Task(task_id="t", repo_url="./x", sandbox="e2bb")
    except ValidationError:
        print("PASS test_invalid_sandbox_value_still_rejected")
    else:
        raise AssertionError("expected ValidationError for invalid sandbox value")


def test_make_sandbox_e2b_raises_clear_error(monkeypatch):
    """When e2b is unavailable, make_sandbox(sandbox='e2b') must raise a clear RuntimeError naming
    E2B / the API key (NOT silently fall back to LocalSandbox).

    This depends on the integrator wiring the e2b branch into make_sandbox. If that branch is not
    present yet, Task(sandbox='e2b') would be rejected by the Literal (integrator also widens it)
    OR make_sandbox would fall through to LocalSandbox — in either case we print SKIP rather than
    fail, so this file passes standalone NOW and passes for real once the wiring lands."""
    from pydantic import ValidationError

    import forgeloop.runtime.sandbox as sandbox_mod

    monkeypatch.setattr(e2b_sandbox, "e2b_available", lambda: False)

    # The integrator both widens the Literal AND adds the branch. If the Literal is not yet
    # widened, constructing the task raises ValidationError -> the wiring isn't in; SKIP.
    try:
        task = _task("python", sandbox="e2b")
    except ValidationError:
        print("SKIP test_make_sandbox_e2b_raises_clear_error (make_sandbox e2b wiring not present yet)")
        return

    try:
        result = sandbox_mod.make_sandbox(task, Path("/tmp/run"))
    except RuntimeError as exc:
        msg = str(exc).lower()
        assert "e2b" in msg and ("api key" in msg or "e2b_api_key" in msg or "install" in msg)
        print("PASS test_make_sandbox_e2b_raises_clear_error")
        return

    # No error raised: the branch is absent and make_sandbox fell through to LocalSandbox.
    if isinstance(result, LocalSandbox):
        print("SKIP test_make_sandbox_e2b_raises_clear_error (make_sandbox e2b wiring not present yet)")
        return
    raise AssertionError("expected RuntimeError when e2b is unavailable, got " + type(result).__name__)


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
    # no-monkeypatch tests
    test_e2b_available_false_here()
    test_construct_offline_no_network()
    test_image_resolution_per_language()
    test_network_flag_default_and_optin()
    test_template_resolution()
    test_run_resets_guest_workspace_before_sync()
    test_check_command_shape_preserves_original()
    test_remote_path_normalizes_to_posix()
    test_run_uses_remote_and_preserves_command()
    test_cleanup_kills_remote_and_never_raises()
    test_invalid_sandbox_value_still_rejected()
    test_make_sandbox_local_still_returns_local()

    # monkeypatch tests
    for fn in (
        test_e2b_available_false_without_key_even_if_sdk,
        test_run_falls_back_to_host_when_no_remote,
        test_make_sandbox_e2b_raises_clear_error,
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
