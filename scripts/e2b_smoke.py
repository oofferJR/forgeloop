"""One-command proof that `sandbox: e2b` works the moment you set E2B_API_KEY.

This is the live smoke for forgeloop's E2B Firecracker microVM backend. It boots a *real*
microVM through the exact SDK surface that forgeloop/runtime/e2b_sandbox.py uses, runs a trivial
command INSIDE the guest, asserts the output, and always tears the sandbox down. If it prints
PASS, the network/SDK/auth/template path that E2BSandbox depends on is proven end-to-end — so a
real `forgeloop run <task> ... sandbox: e2b` will reach the guest.

What it deliberately mirrors from e2b_sandbox.py (so a PASS here means the real backend boots):
  * the SDK import order: `from e2b_code_interpreter import Sandbox`, fallback `from e2b import Sandbox`
  * booting with an E2B *TEMPLATE* id/alias (NOT a Docker image): Sandbox(template=..., api_key=...)
  * the same template resolution: E2B_TEMPLATE env var, else the stock "base" template
  * executing inside the guest via `sandbox.commands.run(...)`
  * an unconditional teardown via `sandbox.kill()` in a finally block

Run it:  python scripts/e2b_smoke.py
Set the key first: export E2B_API_KEY=...   (PowerShell: $env:E2B_API_KEY = "...")
Optionally pin a template: export E2B_TEMPLATE=my-python-template

Exit codes: 0 = the microVM booted and the in-guest check passed; non-zero = no key set, the
SDK is missing, or the boot/exec/assert failed (the message says which). With NO key it exits
non-zero immediately with a clear instruction — it never hangs waiting on the network.

Heavy/SDK imports live inside main() so merely importing this module is cheap and offline.
"""
from __future__ import annotations

import os
import sys

# Must match forgeloop/runtime/e2b_sandbox.py so this smoke exercises the real backend's config.
_API_KEY_ENV = "E2B_API_KEY"
_E2B_TEMPLATE_ENV = "E2B_TEMPLATE"
_DEFAULT_E2B_TEMPLATE = "base"

# A unique sentinel we echo inside the guest and assert on the way back out.
_SENTINEL = "forgeloop-e2b-ok"


def _import_sandbox_cls():
    """Import the e2b SDK Sandbox class with the SAME import order as e2b_sandbox.py.

    The interpreter SDK is the supported surface; fall back to the bare `e2b` package. Raises a
    clear RuntimeError naming the pip install line when neither is importable."""
    try:
        try:
            from e2b_code_interpreter import Sandbox as _Sandbox
        except ImportError:
            from e2b import Sandbox as _Sandbox
    except ImportError as exc:  # neither SDK is installed
        raise RuntimeError(
            "the e2b SDK is not installed: pip install e2b-code-interpreter "
            "(or `pip install e2b`). Missing: " + str(exc)
        ) from exc
    return _Sandbox


def main() -> int:
    api_key = os.environ.get(_API_KEY_ENV)
    if not api_key:
        # No key -> do NOT touch the network and do NOT hang. Tell the user exactly what to do.
        print(
            f"{_API_KEY_ENV} is not set. The E2B microVM smoke needs a real E2B API key to boot a\n"
            "guest. Get one at https://e2b.dev/dashboard and set it, then re-run:\n"
            "  PowerShell:  $env:E2B_API_KEY = \"<your-key>\"\n"
            "  bash/zsh:    export E2B_API_KEY=<your-key>\n"
            "  (optional)   set E2B_TEMPLATE to a prebuilt template id; defaults to \"base\".\n"
            "Then:  python scripts/e2b_smoke.py",
            file=sys.stderr,
        )
        return 2

    # Resolve the E2B TEMPLATE exactly like e2b_sandbox._resolve_template's env/default fallback.
    # This is an E2B template id/alias, NEVER a Docker image.
    template = os.environ.get(_E2B_TEMPLATE_ENV) or _DEFAULT_E2B_TEMPLATE

    try:
        sandbox_cls = _import_sandbox_cls()
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 3

    print(f"Booting E2B microVM from template {template!r} ...")
    sandbox = None
    try:
        # Boot the guest with the TEMPLATE id and the API key — same call shape as
        # E2BSandbox.prepare(): Sandbox(template=..., api_key=...).
        sandbox = sandbox_cls(template=template, api_key=api_key)

        # Run a trivial command INSIDE the guest and capture stdout (same surface E2BSandbox.run
        # uses: sandbox.commands.run(...)).
        result = sandbox.commands.run(f"echo {_SENTINEL}")
        stdout = (getattr(result, "stdout", "") or "")
        exit_code = getattr(result, "exit_code", 0) or 0

        if exit_code != 0:
            print(
                f"FAIL: in-guest command exited {exit_code}. stdout={stdout!r} "
                f"stderr={getattr(result, 'stderr', '')!r}",
                file=sys.stderr,
            )
            return 4
        if _SENTINEL not in stdout:
            print(
                f"FAIL: expected {_SENTINEL!r} in guest stdout, got {stdout!r}",
                file=sys.stderr,
            )
            return 5

        print(f"In-guest output: {stdout.strip()!r}")
        print("PASS: E2B microVM booted, ran a command inside the guest, and returned the sentinel.")
        return 0
    except Exception as exc:  # noqa: BLE001 — surface any SDK/network/auth/boot failure clearly
        print(f"FAIL: E2B microVM smoke failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 6
    finally:
        # ALWAYS tear the microVM down so a failed/early-exit run never leaks a running guest.
        if sandbox is not None:
            try:
                sandbox.kill()
            except Exception:  # noqa: BLE001 — teardown must never raise
                pass


if __name__ == "__main__":
    raise SystemExit(main())
