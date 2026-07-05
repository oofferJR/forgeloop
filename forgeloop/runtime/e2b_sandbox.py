"""E2BSandbox — Firecracker microVM isolation behind the same Sandbox interface.

WHY a third backend. LocalSandbox runs on the host (no boundary at all). DockerSandbox is a real
boundary, but Docker shares the host kernel: a kernel-level escape in untrusted repo code defeats
it. For genuinely untrusted, real-world repos we want a *microVM* — a Firecracker guest with its
own kernel — so the blast radius of malicious build/test code is a throwaway VM, not the host.
E2B is the concrete microVM backend used here; it boots a Firecracker guest per sandbox and gives
us a tiny file/command API into it. (Modal and gVisor are alternative microVM/sandboxing backends
with the same shape; E2B is the one wired up.)

STRATEGY — mirror DockerSandbox exactly so the loop code never changes. The git workspace is
prepared on the HOST via git_ops (the throwaway clone, base sha, reset-between-attempts, the
computed `git diff` patch, and the allowed/forbidden path enforcement of materialize_files all
stay host-side and unchanged). Only the verifier `setup` + `checks` execute *inside* the remote
microVM: before each check run we sync the current host workspace files into the guest, then exec
the command there. reset()/patch()/files_changed()/materialize() never touch the network — they
are byte-for-byte the host-git operations DockerSandbox uses. (The guest boots from an E2B
*template* — an E2B image id/alias, NOT a Docker image; see _resolve_template — and each sync wipes
then re-uploads the working tree so host-side resets are mirrored, the way Docker's live mount is.)

The thesis is unchanged: reward = reality. The judge is still the real verifier/compiler/tests
running on the materialized files — the microVM only changes *where* that real check executes, not
what counts as success. A model never grades itself.

DEPENDENCY DISCIPLINE. The e2b SDK is an OPTIONAL, runtime-only dependency. Nothing at import time
imports it or touches the network; constructing E2BSandbox is offline and side-effect free. The SDK
is imported LAZILY inside prepare()/run()/cleanup(), exactly where it is needed, so this module —
and every dry-run/offline path — imports fine on a machine with no e2b installed and no API key.
`make_sandbox` gates on e2b_available() and raises a clear install/API-key error instead of
silently degrading, exactly like DockerSandbox gates on docker_available().
"""
from __future__ import annotations

import os
from pathlib import Path

from forgeloop.runtime import git_ops
from forgeloop.runtime.command_runner import CmdResult, run_command
from forgeloop.runtime.docker_sandbox import image_for
from forgeloop.runtime.patch_apply import materialize_files
from forgeloop.runtime.sandbox import Sandbox
from forgeloop.schemas.task import Task

# Where the workspace lives inside the microVM guest (mirrors DockerSandbox's /workspace mount).
_REMOTE_WORKSPACE = "/workspace"

# Env var the user must set to authenticate against the E2B service.
_API_KEY_ENV = "E2B_API_KEY"

# Env var / default for the E2B TEMPLATE to boot from (see _resolve_template). This is an E2B
# template id/alias, NOT a Docker image — they are different namespaces.
_E2B_TEMPLATE_ENV = "E2B_TEMPLATE"
_DEFAULT_E2B_TEMPLATE = "base"


def _resolve_template(task: Task) -> str:
    """Resolve the E2B TEMPLATE the microVM boots from.

    CRITICAL: an E2B template is a prebuilt E2B sandbox identified by an E2B template id/alias — it
    is NOT a Docker registry image name. `verifier.image` is a Docker image (used by DockerSandbox
    and set by the SWE-Gym/R2E-Gym ingest); passing it to E2B verbatim would fail to boot the guest.
    Priority: an explicit `verifier.e2b_template`, else the E2B_TEMPLATE env var, else E2B's stock
    "base" template. For a repo whose tests need specific deps, build a matching E2B template and pin
    it via verifier.e2b_template (or E2B_TEMPLATE)."""
    explicit = getattr(task.verifier, "e2b_template", None)
    if explicit:
        return str(explicit)
    return os.environ.get(_E2B_TEMPLATE_ENV) or _DEFAULT_E2B_TEMPLATE


def e2b_available() -> bool:
    """True iff the e2b SDK is importable AND an E2B_API_KEY is set in the environment.

    Both are required to actually create a microVM: the SDK gives us the client, the key
    authenticates it. We catch ImportError so a machine without the SDK reports False instead of
    blowing up. Returns False here (neither present) without raising or touching the network."""
    if not os.environ.get(_API_KEY_ENV):
        return False
    try:
        # The interpreter SDK is the supported surface; fall back to the bare `e2b` package.
        try:
            import e2b_code_interpreter  # noqa: F401
        except ImportError:
            import e2b  # noqa: F401
    except ImportError:
        return False
    return True


def _import_e2b_sandbox_cls():
    """Lazily import the e2b SDK's Sandbox class. Raises a clear RuntimeError naming the pip
    install line when the SDK is absent — copy of the train_lora dependency-error style."""
    try:
        try:
            from e2b_code_interpreter import Sandbox as _E2BSandbox
        except ImportError:
            from e2b import Sandbox as _E2BSandbox
    except ImportError as exc:
        raise RuntimeError(
            "sandbox: e2b needs the e2b SDK: pip install e2b-code-interpreter "
            "(or `pip install e2b`) and the E2B_API_KEY env var. Missing: " + str(exc)
        ) from exc
    return _E2BSandbox


def _network_enabled(task: Task) -> bool:
    """Tasks opt into network access via `verifier.network: true`; default is no network.
    Mirrors docker_sandbox._network_enabled so the two backends agree on the default."""
    return bool(getattr(task.verifier, "network", False))


class E2BSandbox(Sandbox):
    """Runs verifier commands inside an E2B Firecracker microVM bound to a host git workspace.

    The workspace is prepared and mutated on the HOST (git_ops + materialize_files); the microVM is
    a remote execution surface that the host files are synced into before each check run."""

    is_isolated = True

    def __init__(self, task: Task, run_dir: Path):
        self.task = task
        self.run_dir = Path(run_dir)
        self.workspace = self.run_dir / "workspace"
        self.base: str = ""
        # The microVM boots from an E2B TEMPLATE (an E2B image id/alias), NOT a Docker image.
        self.template: str = _resolve_template(task)
        # verifier.image is a DOCKER image name (used by DockerSandbox / set by ingest). We keep it
        # only as informational metadata — it is NOT used to boot the E2B guest. See _resolve_template.
        self.image: str = image_for(task)
        self.network: bool = _network_enabled(task)
        # Remote handle is created lazily in prepare(); nothing here touches the network.
        self.remote = None

    # --- pure, offline-testable helpers --------------------------------------

    def resolved_template(self) -> str:
        """The E2B template id/alias the guest will boot from. Pure accessor for tests."""
        return self.template

    def resolved_image(self) -> str:
        """The Docker image name resolved for this task (informational only — E2B boots from
        resolved_template(), not this). Pure accessor; kept for parity with DockerSandbox."""
        return self.image

    def network_enabled(self) -> bool:
        """Whether the guest is allowed network access. Pure accessor for tests."""
        return self.network

    # Upgrade 1 note (DEFERRED — E2B is not CI-testable on the CPU box). To carry the same
    # deterministic seeding into the microVM, prefix the guest shell string in _check_command with
    # `export KEY=VAL;` for each entry of forgeloop.runtime.deterministic_env.DEFAULT_SEED_ENV (+
    # self.task.verifier.deterministic_env_extra), or pass them via the e2b SDK's `envs=` on
    # commands.run — gated on self.task.verifier.deterministic_env. Inject ONLY the seed levers (the
    # guest has its own base env); do NOT push build_env's host-merged dict. Leave OFF by default.
    def _check_command(self, command: str) -> str:
        """The shell string that runs a verifier `command` inside the guest workspace.

        We `cd` into the remote workspace and run the user's command verbatim, so the original
        command stays recoverable (run() records it unchanged, exactly like DockerSandbox). Kept
        pure and side-effect free so the command SHAPE can be asserted offline."""
        return f"cd {_REMOTE_WORKSPACE} && {command}"

    def _remote_path(self, rel: str) -> str:
        """Map a workspace-relative path to its absolute path inside the guest (POSIX)."""
        rel_posix = str(rel).replace("\\", "/").lstrip("/")
        return f"{_REMOTE_WORKSPACE}/{rel_posix}"

    def _iter_workspace_files(self):
        """Yield (relative_posix_path, bytes) for every file in the host workspace except the
        .git dir. Used to sync the host workspace into the guest. Pure host fs read."""
        root = self.workspace.resolve()
        if not root.exists():
            return
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            if ".git" in rel.parts:
                continue  # the guest only needs the working tree, never the git db
            yield (rel.as_posix(), path.read_bytes())

    # --- remote lifecycle (lazy SDK; only these touch the network) -----------

    def _reset_remote_workspace(self) -> None:
        """Wipe and recreate the guest workspace so it exactly mirrors the host working tree.

        The host workspace is reset between attempts via `git reset --hard` + `git clean`, which
        DELETES files a prior attempt/candidate created. The guest is synced by WRITING files, which
        can only add/overwrite — so without this wipe a host-side deletion would linger in the guest
        and a check could pass/fail on stale state, breaking reward = reality. DockerSandbox avoids
        this by bind-mounting the host tree live; we reproduce that by mirroring on every sync."""
        if self.remote is None:
            return
        self.remote.commands.run(f"rm -rf {_REMOTE_WORKSPACE} && mkdir -p {_REMOTE_WORKSPACE}")

    def _sync_workspace_to_remote(self) -> None:
        """Mirror the host working tree into the guest at /workspace. We FIRST wipe the guest
        workspace (so host-side resets/deletions are reflected — see _reset_remote_workspace), THEN
        upload every host working-tree file. Called after materialize()/before each check run, this
        is the microVM equivalent of DockerSandbox's live bind mount."""
        if self.remote is None:
            return
        self._reset_remote_workspace()
        for rel, data in self._iter_workspace_files():
            self.remote.files.write(self._remote_path(rel), data)

    def prepare(self) -> str:
        # 1) Prepare the workspace on the HOST first (same as LocalSandbox/DockerSandbox).
        self.base = git_ops.prepare_workspace(
            self.task.repo_url, self.workspace, self.task.base_commit,
            seal_history=self.task.verifier.seal_history,
        )
        # 2) Boot the remote microVM and upload the workspace. Lazy import keeps this module
        #    importable with no SDK installed.
        sandbox_cls = _import_e2b_sandbox_cls()
        try:
            self.remote = sandbox_cls(
                template=self.template,  # an E2B template id/alias, NOT a Docker image
                api_key=os.environ.get(_API_KEY_ENV),
            )
            # Sync the prepared host workspace into the guest (this wipes + recreates /workspace).
            self._sync_workspace_to_remote()
        except Exception as exc:  # noqa: BLE001 — surface any SDK/network failure clearly
            self._rollback_remote()
            raise RuntimeError(f"failed to start E2B microVM sandbox: {exc}") from exc
        return self.base

    def _rollback_remote(self) -> None:
        """Best-effort kill of a partially-created microVM. Never raises."""
        if self.remote is not None:
            try:
                self.remote.kill()
            except Exception:  # noqa: BLE001 — teardown must never raise
                pass
            self.remote = None

    # --- host-side git operations (identical to LocalSandbox/DockerSandbox) ---

    def reset(self) -> None:
        git_ops.reset_to(self.workspace, self.base)

    def materialize(self, files: dict[str, str]) -> list[str]:
        # Written to the host workspace; synced into the guest before the next check run.
        return materialize_files(
            self.workspace, files, self.task.allowed_paths, self.task.forbidden_paths
        )

    def patch(self) -> str:
        return git_ops.compute_patch(self.workspace)

    def files_changed(self) -> list[str]:
        return git_ops.changed_names(self.workspace)

    # --- command execution inside the microVM --------------------------------

    def run(self, command: str, timeout: int) -> CmdResult:
        """Run `command` inside the microVM and return a CmdResult with the ORIGINAL command
        preserved (so trajectories and failure classification see the user's command, not the
        guest wrapper) — exactly like DockerSandbox.run.

        Before each run we re-sync the host workspace into the guest so any files just
        materialized are visible. If the remote handle is missing (e.g. prepare() failed),
        fall back to the host run_command so behavior stays defined rather than crashing."""
        if self.remote is None:
            return run_command(command, self.workspace, timeout=timeout)

        # Re-sync materialized files into the guest workspace before the check executes.
        self._sync_workspace_to_remote()

        shell_cmd = self._check_command(command)
        import time

        start = time.monotonic()
        try:
            exec_res = self.remote.commands.run(shell_cmd, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 — map any SDK error onto a CmdResult, never raise
            return CmdResult(
                command=command,
                exit_code=1,
                stdout="",
                stderr=f"e2b exec error: {exc}",
                duration_s=round(time.monotonic() - start, 3),
            )
        return CmdResult(
            command=command,
            exit_code=getattr(exec_res, "exit_code", 0) or 0,
            stdout=getattr(exec_res, "stdout", "") or "",
            stderr=getattr(exec_res, "stderr", "") or "",
            duration_s=round(time.monotonic() - start, 3),
        )

    def cleanup(self) -> None:
        """Best-effort kill of the remote microVM. Never raises (teardown must be safe)."""
        self._rollback_remote()
