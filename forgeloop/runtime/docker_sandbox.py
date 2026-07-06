"""DockerSandbox — real fs/network isolation behind the same Sandbox interface.

Strategy: the git workspace is prepared on the HOST (via git_ops, exactly like LocalSandbox),
then bind-mounted into a long-lived container at /workspace. Verifier commands run *inside* the
container (`docker exec`), so untrusted/real repos execute under Docker's isolation — by default
with the network disabled (`--network none`). reset/patch/files_changed/materialize all operate
on the host workspace via git_ops, reusing host git unchanged.

Docker is an OPTIONAL, runtime-only dependency: nothing here imports the docker SDK. We shell out
to the `docker` CLI through the existing command_runner, so the package still imports fine on a
machine without Docker. `make_sandbox` raises a clear "install Docker Desktop" error instead of
silently degrading.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from forgeloop.runtime import git_ops
from forgeloop.runtime.command_runner import CmdResult, run_command
from forgeloop.runtime.patch_apply import materialize_files
from forgeloop.runtime.sandbox import Sandbox
from forgeloop.schemas.task import Task

# Default verifier images per language when the task does not pin one.
_DEFAULT_IMAGES = {
    "python": "python:3.12-slim",
    "rust": "rust:1-slim",
}
_FALLBACK_IMAGE = "debian:stable-slim"


def docker_available() -> bool:
    """True iff a usable `docker` CLI is on PATH (we run `docker --version`)."""
    try:
        proc = subprocess.run(
            ["docker", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def image_for(task: Task) -> str:
    """Resolve the container image: explicit task.verifier.image wins, else a per-language
    default, else a generic debian base."""
    if task.verifier.image:
        return task.verifier.image
    return _DEFAULT_IMAGES.get(task.language, _FALLBACK_IMAGE)


def _network_enabled(task: Task) -> bool:
    """Tasks opt into network access via `verifier.network: true`; default is no network."""
    return bool(getattr(task.verifier, "network", False))


_CONTAINER_ID_RE = re.compile(r"^[0-9a-f]{12,64}$")


def _valid_container_id(cid: str) -> bool:
    """A docker container id is a 12-64 char lowercase-hex string. Validating the shape (not
    just non-empty) turns a malformed value into a loud error here instead of a cryptic
    'no such container' at the first `docker exec`."""
    return bool(_CONTAINER_ID_RE.match((cid or "").strip()))


class DockerSandbox(Sandbox):
    """Runs verifier commands inside a Docker container bound to a host git workspace."""

    is_isolated = True

    def __init__(self, task: Task, run_dir: Path):
        self.task = task
        self.run_dir = Path(run_dir)
        self.workspace = self.run_dir / "workspace"
        self.base: str = ""
        self.image: str = image_for(task)
        self.network: bool = _network_enabled(task)
        self.container_id: str = ""

    # --- container lifecycle -------------------------------------------------

    def _docker_run_args(self) -> list[str]:
        """The argv for the long-lived container. Exposed for testing the command shape."""
        # Docker CLI wants forward slashes even on Windows; backslashes in a -v argument are
        # fragile (network paths, special chars). Normalize unconditionally.
        host_mount = str(self.workspace.resolve()).replace("\\", "/")
        v = self.task.verifier
        args = ["docker", "run", "-d", "--rm"]

        # Network: default is full isolation (--network none). A task may opt into network
        # (verifier.network: true); if it ALSO names a network (verifier.network_name), join THAT
        # network — the hook for an operator-provided egress-allowlist proxy — instead of the bridge.
        if not self.network:
            args += ["--network", "none"]
        elif getattr(v, "network_name", None):
            args += ["--network", str(v.network_name)]

        # --- Batch-12 hardening: all OFF/None by default => none of these branches fire and the
        # command is byte-identical to today. Only meaningful for genuinely untrusted repos. ---
        cpu = getattr(v, "cpu_limit", None)
        if cpu is not None:
            args += ["--cpus", str(cpu)]
        mem = getattr(v, "memory_limit", None)
        if mem:
            # Pin memory-swap == memory so the cap is HARD (no swap escape hatch under memory pressure).
            args += ["--memory", str(mem), "--memory-swap", str(mem)]
        pids = getattr(v, "pids_limit", None)
        if pids is not None:
            args += ["--pids-limit", str(pids)]
        if getattr(v, "harden", False):
            # Drop all Linux capabilities, forbid privilege escalation, and make the container root
            # filesystem read-only. /workspace is a bind mount (stays writable); give /tmp a writable
            # tmpfs so tools needing scratch space still work under the read-only rootfs.
            args += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                     "--read-only", "--tmpfs", "/tmp"]

        args += [
            "-v", f"{host_mount}:/workspace",
            "-w", "/workspace",
            self.image,
            "sleep", "infinity",
        ]
        return args

    def _exec_argv(self, command: str) -> list[str]:
        """argv for running a verifier command inside the container."""
        return ["docker", "exec", self.container_id, "sh", "-lc", command]

    def prepare(self) -> str:
        # Prepare the workspace on the host first so the mount has content.
        self.base = git_ops.prepare_workspace(
            self.task.repo_url, self.workspace, self.task.base_commit,
            seal_history=self.task.verifier.seal_history,
        )
        try:
            proc = subprocess.run(
                self._docker_run_args(), capture_output=True, text=True, timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            self._rollback_workspace()
            raise RuntimeError("docker run timed out starting the sandbox container") from exc
        except (FileNotFoundError, OSError) as exc:
            self._rollback_workspace()
            raise RuntimeError(f"could not invoke docker: {exc}") from exc

        if proc.returncode != 0:
            self._rollback_workspace()
            raise RuntimeError(
                "failed to start Docker container for sandbox:\n"
                + (proc.stderr.strip() or proc.stdout.strip())
            )

        cid = proc.stdout.strip()
        if not _valid_container_id(cid):
            self._rollback_workspace()
            raise RuntimeError(
                f"docker run did not return a valid container id (got {cid!r}); "
                "is docker working correctly?"
            )
        self.container_id = cid
        return self.base

    def _rollback_workspace(self) -> None:
        """Remove the host workspace prepared before a failed container start, so a startup
        failure doesn't leave a stale workspace dir behind."""
        try:
            if self.workspace.exists():
                shutil.rmtree(self.workspace)
        except OSError:
            pass

    # --- host-side git operations (identical to LocalSandbox) ----------------

    def reset(self) -> None:
        git_ops.reset_to(self.workspace, self.base)

    def materialize(self, files: dict[str, str]) -> list[str]:
        # Written to the host workspace; visible in the container via the bind mount.
        return materialize_files(
            self.workspace, files, self.task.allowed_paths, self.task.forbidden_paths
        )

    def patch(self) -> str:
        return git_ops.compute_patch(self.workspace)

    def files_changed(self) -> list[str]:
        return git_ops.changed_names(self.workspace)

    # --- command execution inside the container ------------------------------

    # Upgrade 1 note (DEFERRED — not CI-testable on the CPU box). To carry the same deterministic
    # seeding into the container, add `-e KEY=VAL` flags to the `docker exec` argv from
    # forgeloop.runtime.deterministic_env.DEFAULT_SEED_ENV (+ self.task.verifier.deterministic_env_extra)
    # in _exec_argv, gated on self.task.verifier.deterministic_env. Do NOT reuse build_env's host-merged
    # dict here — the container has its own base environment; inject ONLY the seed levers via -e so the
    # guest PATH is untouched. Leave OFF by default. Intentionally left unimplemented until a Docker box
    # can exercise it.
    def run(self, command: str, timeout: int) -> CmdResult:
        """Run `command` inside the container via `docker exec ... sh -lc`.

        We pass the docker argv list as a single shell string to the existing run_command
        (shell=True), and rewrite the recorded `command` back to the original so trajectories
        and failure classification see the user's command, not the docker wrapper."""
        exec_cmd = subprocess.list2cmdline(self._exec_argv(command))
        res = run_command(exec_cmd, self.workspace, timeout=timeout)
        return CmdResult(
            command=command,
            exit_code=res.exit_code,
            stdout=res.stdout,
            stderr=res.stderr,
            duration_s=res.duration_s,
            timed_out=res.timed_out,
        )

    def cleanup(self) -> None:
        if self.container_id:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", self.container_id],
                    capture_output=True, text=True, timeout=30,
                )
            except (subprocess.SubprocessError, OSError):
                pass  # best-effort teardown; cleanup must never raise
            self.container_id = ""
