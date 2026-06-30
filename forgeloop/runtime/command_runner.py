"""Run a shell command in a workspace and capture everything the verifier needs."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from forgeloop.config import MAX_OUTPUT_CHARS


@dataclass
class CmdResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False


def _clip(s: Optional[str]) -> str:
    if not s:
        return ""
    if len(s) <= MAX_OUTPUT_CHARS:
        return s
    head = MAX_OUTPUT_CHARS // 2
    return s[:head] + "\n...[truncated]...\n" + s[-head:]


def run_command(command: str, cwd: str | Path, timeout: int = 900,
                env: Optional[dict] = None) -> CmdResult:
    """Run `command` via the system shell in `cwd`. Never raises on non-zero exit —
    a non-zero exit code is signal, not an error."""
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return CmdResult(
            command=command,
            exit_code=proc.returncode,
            stdout=_clip(proc.stdout),
            stderr=_clip(proc.stderr),
            duration_s=round(time.monotonic() - start, 3),
        )
    except subprocess.TimeoutExpired as exc:
        return CmdResult(
            command=command,
            exit_code=124,
            stdout=_clip(exc.stdout if isinstance(exc.stdout, str) else None),
            stderr=_clip(exc.stderr if isinstance(exc.stderr, str) else None),
            duration_s=round(time.monotonic() - start, 3),
            timed_out=True,
        )
