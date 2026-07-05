"""Sandbox abstraction.

LocalSandbox runs everything on the host inside a disposable git workspace. It is the default
because it needs no Docker and works on Windows today. It is NOT a security boundary — use it
only for trusted, self-generated tasks.

DockerSandbox provides real fs/network isolation behind the same interface, so the loop code
never has to change. See forgeloop/runtime/docker_sandbox.py.
"""
from __future__ import annotations

import os
from pathlib import Path

from forgeloop.runtime import git_ops
from forgeloop.runtime.command_runner import CmdResult, run_command
from forgeloop.runtime.patch_apply import materialize_files
from forgeloop.schemas.task import Task


class Sandbox:
    is_isolated: bool = False

    def prepare(self) -> str: ...
    def reset(self) -> None: ...
    def materialize(self, files: dict[str, str]) -> list[str]: ...
    def run(self, command: str, timeout: int) -> CmdResult: ...
    def patch(self) -> str: ...
    def files_changed(self) -> list[str]: ...
    def cleanup(self) -> None: ...


class LocalSandbox(Sandbox):
    is_isolated = False

    def __init__(self, task: Task, run_dir: Path):
        self.task = task
        self.workspace = Path(run_dir) / "workspace"
        self.base: str = ""

    def prepare(self) -> str:
        self.base = git_ops.prepare_workspace(
            self.task.repo_url, self.workspace, self.task.base_commit,
            seal_history=self.task.verifier.seal_history,
        )
        return self.base

    def reset(self) -> None:
        git_ops.reset_to(self.workspace, self.base)

    def materialize(self, files: dict[str, str]) -> list[str]:
        return materialize_files(
            self.workspace, files, self.task.allowed_paths, self.task.forbidden_paths
        )

    def run(self, command: str, timeout: int) -> CmdResult:
        # Upgrade 1 — deterministic-seeding env injection (OFF by default). build_env MERGES the seed
        # levers onto a copy of os.environ (subprocess.run REPLACES the env, so PATH/venv must be
        # carried through) when the task opts in; with the flag off it returns None and run_command
        # inherits the ambient env => byte-identical.
        from forgeloop.runtime import deterministic_env
        env = deterministic_env.build_env(
            os.environ,
            self.task.verifier.deterministic_env_extra,
            enabled=self.task.verifier.deterministic_env,
        )
        return run_command(command, self.workspace, timeout=timeout, env=env)

    def patch(self) -> str:
        return git_ops.compute_patch(self.workspace)

    def files_changed(self) -> list[str]:
        return git_ops.changed_names(self.workspace)

    def cleanup(self) -> None:
        # Intentionally keep the workspace for inspection; the next run overwrites it.
        return None


def make_sandbox(task: Task, run_dir: Path) -> Sandbox:
    if task.sandbox == "docker":
        # Imported lazily so the package stays importable on machines without the module
        # being needed, and to avoid any import-time cost when running LocalSandbox.
        from forgeloop.runtime.docker_sandbox import DockerSandbox, docker_available

        if not docker_available():
            raise RuntimeError(
                "sandbox: docker requires Docker, but the `docker` CLI was not found or is not "
                "running on this machine. Install Docker Desktop (https://www.docker.com/products/"
                "docker-desktop/) and make sure `docker --version` works — or set `sandbox: local` "
                "to run on the host (NOT isolated; trusted tasks only)."
            )
        return DockerSandbox(task, run_dir)
    if task.sandbox == "e2b":
        from forgeloop.runtime.e2b_sandbox import E2BSandbox, e2b_available

        if not e2b_available():
            raise RuntimeError(
                "sandbox: e2b requires the E2B Firecracker microVM backend, but the e2b SDK or the "
                "E2B_API_KEY env var was not found. Install the SDK (`pip install e2b-code-interpreter` "
                "or `pip install e2b`) and set E2B_API_KEY=<your key> — or set `sandbox: docker` "
                "(container isolation) / `sandbox: local` (host, NOT isolated; trusted tasks only)."
            )
        return E2BSandbox(task, run_dir)
    return LocalSandbox(task, run_dir)
