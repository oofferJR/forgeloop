"""The llama.cpp runtime adapter — the one runtime ForgeLoop's fleet actually drives today.

llama.cpp is the right first (and, for now, only) real adapter: it is the only local runtime that
covers the whole hardware ladder the fleet plans across — full GPU, hybrid CPU/GPU offload, pure
CPU, and mmap-from-SSD — with one binary and one flag set. Everything the planner decides
(``gpu_layers``, ``context``, KV cache type, tensor split) maps onto ``llama-server`` argv, which is
why :class:`~forgeloop.fleet.types.InferenceConfig` looks the way it does.

**The central mechanism: capabilities are DETECTED, never assumed.**

llama.cpp adds, renames and re-types flags continuously. ``--flash-attn`` was a boolean in 2024 and
takes ``on|off|auto`` in recent builds. ``--cache-type-k`` did not always exist. ``--no-webui``,
``--jinja`` and the auto-fit flag are all recent. A fleet that hardcodes a flag list will one day
hand an unknown option to an older build, which exits with a usage error, and the user is told
"ForgeLoop could not start your model" because of an optimization they never asked for.

So this adapter *reads the binary's own ``--help``* and parses it into a
:class:`HelpCapabilities` set: the literal flag spellings this build accepts, and for each one
whether it takes a value. :func:`build_argv` is then gated entirely on that set — **no flag is ever
emitted unless this build's help listed it** — and every flag it wanted but could not use is
recorded in ``BuildResult.dropped`` so the CLI can tell the user "flash attention was requested but
this llama.cpp build does not support it" instead of silently producing a slower server or a
crashed one.

:func:`parse_help`, :func:`parse_version`, :func:`classify_failure` and :func:`build_argv` are
**pure functions over text** — no subprocess, no filesystem, no clock. That is what makes the
interesting behaviour testable: the test suite runs the parser against canned help text from two
different build vintages and asserts that the same ``InferenceConfig`` produces two different,
each-correct command lines.

**Failure classification, and why it earns its place.** When a launch fails, the interesting
information is inside a subprocess's stderr, and the default outcome is that the user sees
``returncode 1``. So :meth:`LlamaCppAdapter.launch` redirects the child to a log file, and on
failure reads the tail, runs it through :func:`classify_failure`, and raises a
:class:`~forgeloop.fleet.runtimes.base.LaunchError` carrying BOTH a machine-readable ``kind``
(``oom`` / ``unknown_arch`` / ``unsupported_quant`` / ``load_failed`` / ``port_in_use``) that the
recovery ladder can act on, AND the raw log lines that a human can read. A raw CUDA error with no
context is a bug in the reporter, not just in the model.

**Security posture: local-only by default, and a scrubbed environment.** The server binds
``127.0.0.1`` unless the caller explicitly sets another host, and it is spawned with the
environment :func:`server_env` builds rather than with ForgeLoop's own — see that function for
what is kept and why, and for the failure it was written to close. llama-server has no authentication by default; binding ``0.0.0.0``
publishes an unauthenticated model endpoint — and, through it, the machine's compute — to every
host on the network. The fleet will honour an explicit override because there are legitimate uses
(a container, a LAN dev box), but it emits a loud note when it does, and it never chooses a
non-loopback host on the user's behalf.

**And a lock on the server itself, as the second layer.** :func:`build_argv` will emit
``--api-key-file`` (never ``--api-key``; see :data:`API_KEY_FLAG` for why a command line is a public
place) so that llama-server refuses requests that carry no key. This exists because the ForgeLoop
gateway — :mod:`forgeloop.fleet.gateway` — only guards the port *it* binds: any other process on
this machine can dial the loopback port llama-server is listening on and, without this flag, use the
model with no credential at all. It is explicitly the **second** lock, not the primary one, because
llama-server reads that file exactly once at startup: revoking a key stops it at the gateway on the
next request and does not stop it here until the server restarts. Fast lock in front, slow bolt
behind. :func:`install_api_key_file` and :func:`remove_api_key_file` are the file's two halves and
the caller owns both.

**Honest limitations.**

* Capability detection is only as good as ``--help``. A build whose help we cannot run (missing
  CUDA DLL, no execute permission) reports no capabilities, and the fleet then launches with the
  conservative baseline flag set — slower, but a command that works, never one that fails.
* Backend detection (cuda/metal/vulkan/...) reads the ``--version`` banner, which not every build
  populates. An empty ``backends`` list means "we could not tell", NOT "CPU only", and the planner
  must treat it as unknown rather than as a negative. The banner also says what the build was
  *compiled* with, never what it can *reach*: a Windows CUDA bundle whose ``cudart64_*.dll`` files
  are missing still prints ``CUDA`` and drives nothing. :meth:`LlamaCppAdapter.probe_devices` is the
  question that separates those, and :func:`parse_device_list` is careful to distinguish "listed
  zero devices" (a definitive negative) from "could not be asked" (unknown).
* Nothing here measures anything. Load time is the only number this module produces, and it is a
  real measurement (spawn -> first successful health probe), not an estimate.
* ``stop()`` terminates the process group it created. A llama-server that spawned grandchildren
  outside that group (it does not today) would survive.

PURE STDLIB (``os``, ``re``, ``shutil``, ``signal``, ``socket``, ``subprocess``, ``urllib``).
Importing this module probes nothing.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.runtimes.base import (
    KIND_BINARY_MISSING,
    KIND_CRASHED,
    KIND_LOAD_FAILED,
    KIND_MODEL_MISSING,
    KIND_OOM,
    KIND_PORT_IN_USE,
    KIND_TIMEOUT,
    KIND_UNKNOWN,
    KIND_UNKNOWN_ARCH,
    KIND_UNSUPPORTED_QUANT,
    LOG_TAIL_LINES,
    LaunchError,
    RuntimeAdapter,
    RuntimeHandle,
    fleet_cache_dir,
    fleet_home,
    now,
    register_adapter,
    tail_lines,
)
from forgeloop.fleet.memory import normalize_extra_key as _normalize_extra_key
from forgeloop.fleet.types import FleetError, InferenceConfig, ModelProfile, RuntimeProfile
from forgeloop.fleet.util import PathLike, probe_spawn_kwargs

#: Module logger. Used only for the handful of best-effort filesystem operations that must not
#: raise (removing the key file after a stop) — everything a user needs to act on travels on a
#: :class:`~forgeloop.fleet.runtimes.base.LaunchError` or in ``BuildResult.dropped`` instead.
LOG = logging.getLogger("forgeloop.fleet.runtimes.llamacpp")

# =============================================================================================
# Constants
# =============================================================================================
RUNTIME_NAME: str = "llama.cpp"

#: Default port for a fleet-launched server. 11455 is outside IANA's registered range, outside the
#: ephemeral range every OS allocates from (so the OS will not hand it to something else while we
#: are deciding), and deliberately NOT llama.cpp's own 8080 — 8080 is the most contended port on a
#: developer machine, and a fleet that fights a dev server for it wastes the user's time. The picker
#: falls back to an OS-assigned port when it is busy, so this is a preference, not a requirement.
DEFAULT_PORT: int = 11455

#: The only host the fleet will choose on its own. See the module docstring: llama-server is
#: unauthenticated, so a non-loopback bind is a decision only the user may make.
DEFAULT_HOST: str = "127.0.0.1"

#: Environment variable naming an explicit binary. FORGELOOP_* namespace, per repo convention.
BINARY_ENV_VAR: str = "FORGELOOP_LLAMA_SERVER"

#: Binary names, newest spelling first. Upstream renamed ``server`` to ``llama-server`` in 2024;
#: both are still in the wild (distro packages, old builds, vendored copies).
BINARY_NAMES: Tuple[str, ...] = ("llama-server", "llama-server.exe", "server", "server.exe")

#: Seconds allowed for the ``--version`` / ``--help`` probes. Generous enough for a cold CUDA DLL
#: load on Windows (which can take seconds the first time), short enough that detection on a broken
#: install fails fast instead of hanging the CLI.
PROBE_TIMEOUT_S: float = 20.0

#: How long :meth:`LlamaCppAdapter.launch` waits for the server to answer ``/health``. A 70B model
#: from a cold page cache on a spinning disk really can take minutes; the default is generous and
#: the caller is expected to lower it when it knows the model is small.
DEFAULT_READY_TIMEOUT_S: float = 300.0

#: Gap between readiness probes. 0.25 s costs ~1200 no-op HTTP attempts over a 5-minute load, which
#: is nothing, and keeps "ready" latency under a quarter second for a small model.
READY_POLL_INTERVAL_S: float = 0.25

#: Per-probe HTTP timeout during startup. Short: a loading llama-server does not accept the
#: connection at all, so a long timeout only delays noticing the process died.
PROBE_HTTP_TIMEOUT_S: float = 2.0

#: Grace period between the polite stop signal and SIGKILL/TerminateProcess.
DEFAULT_STOP_GRACE_S: float = 10.0

#: The flag that gives llama-server its own authentication, and the ONLY spelling ForgeLoop will
#: emit for it. llama.cpp offers two: ``--api-key KEY`` and ``--api-key-file FNAME``. The first is
#: never used here and :func:`build_argv` refuses to pass it through from ``extra`` either, because
#: a command line is public: on Linux it is ``/proc/<pid>/cmdline``, readable by every process of
#: the same user and printed by ``ps``; on Windows every process lister and one WMI query shows it;
#: and it would land verbatim in the launch log this module writes for diagnostics. A 0600 file is
#: the only defensible way to hand a secret to a child process without a pipe.
API_KEY_FLAG: str = "--api-key-file"

#: Where a launch's key file lives: ``<fleet cache>/run/``. Deliberately NOT one of
#: :data:`forgeloop.fleet.cache.SUBDIRS` — those five are regenerable caches that a user may delete
#: at any time, and this is a live file a running server was started against. ``run/`` says what it
#: is: state that belongs to a process, not to a cache. :func:`forgeloop.fleet.keys.write_api_key_file`
#: makes the directory 0700 on POSIX before it writes into it.
API_KEY_DIR: str = "run"

#: Filename prefix for that file. The suffix is the key's PUBLIC id (see
#: :func:`forgeloop.fleet.keys.key_id_for`), which is safe to print, is derived from the digest
#: rather than from the key, and makes the name deterministic for a given key — so a test with an
#: injected rng gets a predictable path, and two sessions holding the same key share one file
#: instead of racing over two.
API_KEY_FILE_PREFIX: str = "llama-api-keys-"

#: Extension. Plain ``.txt`` because that is what it is: one key per line, LF, no structure.
API_KEY_FILE_SUFFIX: str = ".txt"

#: How long a file in :data:`API_KEY_DIR` must have gone untouched before :func:`sweep_api_key_files`
#: treats it as residue from a session that died without cleaning up. **A prior, not a measurement**,
#: and chosen from the two failure directions rather than from a feeling: too short and a sweep
#: deletes a live long-running session's key file, which costs that session its next *relaunch*
#: (recovery or a tuned winner) because :meth:`LlamaCppAdapter.launch` refuses to start
#: unauthenticated; too long and plaintext keys for dead servers sit on disk. One day is longer than
#: any launch, recovery ladder or autotune cycle — all of which rewrite the file — and short enough
#: that a machine that crashed yesterday is clean by the next time the fleet is used.
STALE_API_KEY_FILE_S: float = 24.0 * 3600.0

#: Directories to search after the environment variable and PATH. Ordered most-specific first.
#: Deliberately short: a long list of guesses is a slow no-op on the machines that need it least.
_COMMON_DIRS_WINDOWS: Tuple[str, ...] = (
    r"%LOCALAPPDATA%\llama.cpp",
    r"%LOCALAPPDATA%\Programs\llama.cpp",
    r"%ProgramFiles%\llama.cpp",
    r"C:\llama.cpp",
    r"%USERPROFILE%\llama.cpp\build\bin\Release",
    r"%USERPROFILE%\llama.cpp\build\bin",
    r"%USERPROFILE%\scoop\apps\llama-cpp\current",
)
_COMMON_DIRS_DARWIN: Tuple[str, ...] = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "~/llama.cpp/build/bin",
    "~/.local/bin",
)
_COMMON_DIRS_POSIX: Tuple[str, ...] = (
    "/usr/local/bin",
    "/usr/bin",
    "/opt/llama.cpp/bin",
    "~/llama.cpp/build/bin",
    "~/.local/bin",
)


# =============================================================================================
# Subprocess plumbing (injectable)
# =============================================================================================
@dataclass
class CommandResult:
    """Outcome of running a probe command. ``ok`` is a *usable* result, not merely exit code 0.

    llama.cpp's ``--version`` prints to stderr and some builds exit non-zero for it, so "did this
    tell us anything?" cannot be answered by the return code alone. ``text`` is stdout and stderr
    concatenated for exactly that reason: the caller wants the content, and which stream carried it
    is a detail that has changed between builds."""

    argv: List[str] = field(default_factory=list)
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None

    @property
    def text(self) -> str:
        """stdout + stderr, in that order. The parsers take this."""
        return f"{self.stdout}\n{self.stderr}" if self.stderr else self.stdout

    @property
    def ok(self) -> bool:
        """Did the command run and produce output? Exit code is deliberately not consulted."""
        return self.error is None and bool(self.text.strip())


#: A probe runner: argv + timeout -> CommandResult. Injected in tests so the suite never spawns
#: anything, and injectable in production so a future sandbox can route probes through it.
Runner = Callable[[Sequence[str], float], CommandResult]


def default_runner(argv: Sequence[str], timeout_s: float = PROBE_TIMEOUT_S) -> CommandResult:
    """Run ``argv``, capture both streams, never raise. Failures come back as ``error``.

    Every plausible failure of "ask a binary to describe itself" — not found, not executable, hung,
    wrong architecture, missing DLL — is a normal outcome of DETECTION, not an exception. Decoding
    uses ``errors="replace"`` because llama.cpp prints device names straight from the driver and
    those are not always valid UTF-8 on Windows.

    Spawn policy comes from :func:`forgeloop.fleet.util.probe_spawn_kwargs` — shared with the
    hardware profiler and the benchmark's memory sampler, so that a probe cannot flash a console
    window on Windows or steal a keystroke from the CLI's stdin. This function used to spell its
    own ``subprocess.run`` and did neither, which meant ``fleet scan`` and ``forgeloop doctor``
    both popped a window on every run just to ask llama-server its version."""
    args = [str(a) for a in argv]
    try:
        proc = subprocess.run(  # noqa: S603 - argv is built from a resolved binary path
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
            **probe_spawn_kwargs(),
        )
    except FileNotFoundError as exc:
        return CommandResult(argv=args, error=f"not found: {exc}")
    except PermissionError as exc:
        return CommandResult(argv=args, error=f"not executable: {exc}")
    except subprocess.TimeoutExpired:
        return CommandResult(argv=args, error=f"timed out after {timeout_s:g}s")
    except OSError as exc:
        return CommandResult(argv=args, error=f"could not run: {exc}")
    return CommandResult(
        argv=args,
        returncode=proc.returncode,
        stdout=(proc.stdout or b"").decode("utf-8", errors="replace"),
        stderr=(proc.stderr or b"").decode("utf-8", errors="replace"),
    )


# =============================================================================================
# HTTP plumbing (injectable)
# =============================================================================================
#: url + timeout -> (status, body). Raises OSError when the connection itself fails, which is the
#: normal state while a server is still loading and must be distinguishable from an HTTP error.
Fetcher = Callable[[str, float], Tuple[int, str]]


def http_get(url: str, timeout_s: float = PROBE_HTTP_TIMEOUT_S) -> Tuple[int, str]:
    """GET ``url``; return ``(status, body)``. HTTP errors return their status; transport errors raise.

    The split matters for readiness polling: a refused connection means "not up yet, keep waiting",
    while an HTTP 503 means "up, still loading" and an HTTP 404 means "up, but this build has no
    such endpoint — try the fallback". Collapsing all three into an exception would make the poller
    unable to tell a loading server from a missing one."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - loopback http
            body = resp.read(65536).decode("utf-8", errors="replace")
            return int(getattr(resp, "status", 200) or 200), body
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(65536).decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return int(exc.code), body
    except urllib.error.URLError as exc:
        raise OSError(f"GET {url} failed: {exc.reason}") from exc


# =============================================================================================
# Help-text parsing — the heart of capability detection. PURE.
# =============================================================================================
#: A token that is a flag: one or two dashes, then a letter, then letters/digits/dashes. Excludes
#: section rules (``-----``), negative numbers in defaults, and bare dashes.
_FLAG_TOKEN = re.compile(r"^--?[A-Za-z][A-Za-z0-9-]*$")

#: A token that is an argument PLACEHOLDER rather than the start of the description column:
#: ``N``, ``FNAME``, ``SPLIT``, ``[on|off|auto]``, ``{none,linear,yarn}``, ``<n>``, ``0..1``.
#: All-caps (never mixed case — "RoPE" starting a description must not be mistaken for one) or an
#: explicitly bracketed group.
_PLACEHOLDER_TOKEN = re.compile(r"^([A-Z][A-Z0-9_.:/-]*|\[.*|\{.*|<.*|[0-9][0-9.]*(\.\.[0-9.]+)?)$")

#: Flag spelling -> capability token stored in :attr:`RuntimeProfile.features`. The vocabulary is
#: the one ``types.RuntimeProfile`` documents (``flash_attn``, ``kv_quant``, ``tensor_split``,
#: ``draft_model``, ``moe_offload``) plus the few the fleet's own build path queries by name.
_FEATURE_MAP: Dict[str, str] = {
    "--flash-attn": "flash_attn",
    "-fa": "flash_attn",
    "--cache-type-k": "kv_quant",
    "-ctk": "kv_quant",
    "--cache-type-v": "kv_quant",
    "-ctv": "kv_quant",
    "--tensor-split": "tensor_split",
    "-ts": "tensor_split",
    "--split-mode": "split_mode",
    "-sm": "split_mode",
    "--n-gpu-layers": "gpu_offload",
    "-ngl": "gpu_offload",
    "--draft-model": "draft_model",
    "--model-draft": "draft_model",
    "-md": "draft_model",
    "--n-cpu-moe": "moe_offload",
    "--cpu-moe": "moe_offload",
    "--override-tensor": "moe_offload",
    "-ot": "moe_offload",
    "--no-mmap": "no_mmap",
    "--mlock": "mlock",
    "--parallel": "parallel",
    "-np": "parallel",
    "--jinja": "jinja",
    "--fit": "fit",
    "--ctx-size": "ctx_size",
    "-c": "ctx_size",
    "--metrics": "metrics",
    "--no-webui": "no_webui",
    "--alias": "alias",
    "--ubatch-size": "ubatch",
    "-ub": "ubatch",
    "--rpc": "rpc",
    # Not a tuning knob: this is what lets the fleet put a lock on the upstream itself, so a
    # caller (the CLI, `session.start(gateway=True)`) can ask `profile.supports("api_key_file")`
    # before promising a user defence in depth this particular build cannot provide.
    "--api-key-file": "api_key_file",
}

#: The backend names that mean "this build can put layers on an accelerator". Spelled once because
#: two lists would disagree the first time a backend was added to one of them.
GPU_BACKEND_TOKENS: Tuple[str, ...] = ("cuda", "rocm", "metal", "vulkan", "sycl", "musa", "cann")

#: Backend tokens looked for in the ``--version`` banner. Best-effort; see the module docstring.
_BACKEND_TOKENS: Tuple[Tuple[str, str], ...] = (
    ("cuda", "cuda"),
    ("rocm", "rocm"),
    ("hipblas", "rocm"),
    ("metal", "metal"),
    ("vulkan", "vulkan"),
    ("sycl", "sycl"),
    ("cann", "cann"),
    ("musa", "musa"),
    ("blas", "blas"),
)


@dataclass
class HelpCapabilities:
    """What one specific llama-server build accepts, as read from its own ``--help``.

    ``flags`` holds LITERAL spellings (``"--ctx-size"``, ``"-c"``) because that is what
    :func:`build_argv` must emit — a build that only knows ``--model-draft`` must not be handed
    ``--draft-model``, and the only way to know which it is, is that the help text said so.

    ``placeholders`` maps a flag to its argument placeholder as printed (``"N"``,
    ``"[on|off|auto]"``) or ``""`` for a boolean switch. This is how the vintage difference in
    ``--flash-attn`` is handled without a version comparison: if the build prints a placeholder,
    the flag takes a value and we pass ``on``; if it prints none, it is a bare switch.

    ``source`` records where the set came from — ``"help"`` (parsed), ``"baseline"`` (the
    conservative fallback used when help could not be read), or ``"declared"`` (handed in by a
    caller, e.g. a test). An empty ``flags`` with ``source="help"`` means the parse found nothing,
    which is itself information: the build is not a llama-server, or is broken."""

    flags: frozenset = field(default_factory=frozenset)
    placeholders: Dict[str, str] = field(default_factory=dict)
    version: str = ""
    source: str = "help"

    #: Flags that have existed in llama-server since long before ForgeLoop, used when ``--help``
    #: could not be read at all. Every one of these predates the 2024 ``server`` -> ``llama-server``
    #: rename, so emitting them at worst produces a slow server, never an unknown-flag exit.
    BASELINE_FLAGS: ClassVar[Tuple[str, ...]] = (
        "--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl",
        "--threads", "-t", "--batch-size", "-b", "--host", "--port", "--alias",
    )

    @classmethod
    def baseline(cls, version: str = "") -> "HelpCapabilities":
        """The conservative fallback set. Used when the binary would not tell us what it supports.

        Deliberately excludes every tuning flag the fleet would like (flash attention, KV quant,
        tensor split): if we cannot read the help, we do not gamble with the flags that are new."""
        placeholders = {f: "" if f in ("--mlock", "--no-mmap") else "N" for f in cls.BASELINE_FLAGS}
        placeholders["--model"] = placeholders["-m"] = "FNAME"
        placeholders["--host"] = "HOST"
        placeholders["--alias"] = "NAME"
        return cls(flags=frozenset(cls.BASELINE_FLAGS), placeholders=placeholders,
                   version=version, source="baseline")

    @classmethod
    def declared(cls, flags: Iterable[str], *, valued: Iterable[str] = (), version: str = "") -> "HelpCapabilities":
        """Build a capability set directly from a list of flags. For tests and for callers that
        already know the build (a container image with a pinned llama.cpp, say).

        ``valued`` names the subset that takes an argument; anything not in it is a bare switch."""
        flag_set = frozenset(str(f) for f in flags)
        valued_set = {str(v) for v in valued}
        placeholders = {f: ("VALUE" if f in valued_set else "") for f in flag_set}
        return cls(flags=flag_set, placeholders=placeholders, version=version, source="declared")

    # -- queries ------------------------------------------------------------------------------
    @property
    def known(self) -> bool:
        """Did we learn anything at all? ``False`` forces :func:`build_argv` onto the baseline."""
        return bool(self.flags)

    def has(self, *names: str) -> bool:
        """Does this build accept ANY of these spellings?"""
        return any(n in self.flags for n in names)

    def spelling(self, *names: str) -> Optional[str]:
        """The first of ``names`` this build accepts, or ``None``.

        Order is the caller's preference order, so ``spelling("--draft-model", "--model-draft")``
        prefers the modern name and silently accepts the legacy one."""
        for n in names:
            if n in self.flags:
                return n
        return None

    def takes_value(self, name: str) -> bool:
        """Does ``name`` take an argument on this build? ``False`` for bare switches and unknowns."""
        return bool(self.placeholders.get(name, ""))

    @property
    def features(self) -> set:
        """Normalized capability tokens for :attr:`RuntimeProfile.features`.

        This is the vocabulary the *planner* queries (``profile.supports("flash_attn")``); the
        literal spellings above are what the *command builder* emits. Keeping them separate is what
        lets a flag be renamed upstream without touching the planner."""
        return {_FEATURE_MAP[f] for f in self.flags if f in _FEATURE_MAP}


def parse_help(text: str) -> HelpCapabilities:
    """Parse ``llama-server --help`` into a capability set. PURE — text in, dataclass out.

    The mechanism, and why it survives reformatting. llama.cpp's help has changed layout several
    times (aligned two-column, then wrapped descriptions, then ``(env: LLAMA_ARG_*)`` continuation
    lines, then ``----- section -----`` rules), so this does NOT depend on column positions.
    Instead, for every line whose first non-space character is ``-`` it walks tokens left to right
    and stops at the first token that is neither a flag nor an argument placeholder — which is, by
    construction, the first word of the description. That rule is stable across every vintage
    because it depends only on the shape of the tokens, not on how they are laid out:

        ``-ngl, --n-gpu-layers N    number of layers to store in VRAM``
          flag    flag          placeholder  ^-- description starts here, stop.

    Placeholders are recognised as all-caps words (``N``, ``FNAME``, ``SPLIT``) or bracketed groups
    (``[on|off|auto]``, ``{none,linear,yarn}``, ``<n>``). Mixed-case words are treated as prose,
    which is why a description opening with ``RoPE`` is not mistaken for an argument.

    Two known limitations, both stated because they are the only ways this can be wrong:

    * A wrapped description line that begins with a dash would be scanned as an option line. In
      practice llama.cpp indents continuations and starts them with ``(`` or a word, so no such
      line exists today — and the failure mode if one appeared is a phantom flag in the set, which
      would make :func:`build_argv` emit something the build rejects. That is why the launcher
      classifies startup failures rather than trusting the command it built.
    * A boolean switch whose description happens to open with an ALL-CAPS word would have that word
      recorded as its placeholder, making :meth:`HelpCapabilities.takes_value` say True. Only two
      flags consult that (``--flash-attn`` and ``--fit``), and both print a real bracketed
      placeholder in the builds that take a value, so the misreading has no path to the argv today.
    """
    flags: set = set()
    placeholders: Dict[str, str] = {}
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if not stripped.startswith("-"):
            continue
        line_flags: List[str] = []
        placeholder = ""
        for token in re.split(r"[,\s]+", stripped):
            tok = token.strip().strip(",")
            if not tok:
                continue
            if _FLAG_TOKEN.match(tok):
                if placeholder:
                    # A flag AFTER a placeholder means we already crossed into a new option group
                    # on the same line (rare, e.g. "-ts SPLIT, --tensor-split SPLIT"). Keep going;
                    # the placeholder applies to every spelling on the line either way.
                    line_flags.append(tok)
                else:
                    line_flags.append(tok)
                continue
            if line_flags and not placeholder and _PLACEHOLDER_TOKEN.match(tok):
                placeholder = tok
                continue
            break  # description column reached
        for f in line_flags:
            flags.add(f)
            # First sighting wins: llama.cpp lists each flag once, and if a later prose line ever
            # produced a phantom re-sighting we prefer the real declaration's placeholder.
            placeholders.setdefault(f, placeholder)
    return HelpCapabilities(flags=frozenset(flags), placeholders=placeholders, source="help")


def parse_version(text: str) -> str:
    """Extract llama.cpp's build id from a ``--version`` banner: ``"4589 (a2b3c4d)"``.

    Returns ``""`` when the text carries no recognisable version, which is a legitimate outcome —
    some distro builds print nothing useful — and must not be confused with version ``0``. The
    build number is a monotonically increasing CI counter, so it is comparable; the fleet does not
    compare it, because capability detection reads ``--help`` instead. It is carried purely so the
    user can report "I am on build 4589" when something is wrong."""
    m = re.search(r"version:\s*([0-9]+)\s*\(([0-9a-fA-F]{4,40})\)", text or "")
    if m:
        return f"{m.group(1)} ({m.group(2)})"
    m = re.search(r"^\s*version:\s*(.+)$", text or "", flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    return ""


def parse_backends(version_text: str) -> List[str]:
    """Best-effort accelerator list from the ``--version`` banner. Sorted, ``cpu`` always included.

    Scans ONLY the version output, never the help text: the help lists ``--rpc`` and other
    backend-named flags on every build regardless of what was compiled in, so scanning it would
    report accelerators that do not exist. An empty-but-for-``cpu`` list therefore means "the
    banner did not say", which is the common case on older builds — the planner must read it as
    UNKNOWN, not as a denial of GPU support."""
    low = (version_text or "").lower()
    found = {"cpu"}
    for token, backend in _BACKEND_TOKENS:
        if token in low:
            found.add(backend)
    return sorted(found)


# =============================================================================================
# Device enumeration — the one probe that can DISPROVE a GPU build
# =============================================================================================
#: The flag that asks a llama.cpp binary to enumerate the compute devices its compiled-in backend
#: can actually see, and exit. Recent builds have it; older ones exit with a usage error, which is
#: why :func:`parse_device_list` has an explicit "this build does not support the question" state.
DEVICE_LIST_FLAG: str = "--list-devices"

#: ``--list-devices`` named at least one device. The backend loaded and found hardware.
DEVICES_LISTED: str = "listed"

#: The binary printed its ``Available devices:`` header and then nothing (or a literal ``(none)``).
#: **This is a definitive negative**, and it is the only state in this module that proves something
#: rather than failing to observe it: the build ran, it reached the point of enumerating devices,
#: and its answer was zero. For a GPU build that means the accelerator backend did not load — the
#: usual cause on Windows being that the CUDA/HIP runtime DLLs are not beside the binary.
DEVICES_NONE: str = "none"

#: We could not tell. The flag is not supported by this build, the binary would not run, or it
#: printed something with no device section in it. Callers must treat this as UNKNOWN and not as a
#: denial — an older build with a perfectly good CUDA backend lands here.
DEVICES_UNKNOWN: str = "unknown"

#: Device-id prefixes that are NOT an accelerator. llama.cpp's device list includes the CPU backend
#: on builds new enough to register it, and ``RPC`` entries are compute on *another* machine. A GPU
#: build that lists only these has still failed to find a GPU, so :attr:`DeviceProbe.accelerators`
#: filters them out and the installer's verdict is taken from that, not from the raw count.
NON_ACCELERATOR_DEVICE_IDS: Tuple[str, ...] = ("cpu", "blas", "rpc")

#: A device line inside the ``Available devices:`` block:
#: ``  CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)``. The id is required to be a bare
#: identifier so that a wrapped description line (which starts with a word and no colon, or with
#: punctuation) is not mistaken for a device.
_DEVICE_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9_.+-]*)\s*:\s*(.+?)\s*$")

#: The header. Anchored at the start of the (stripped) line so that ``--help``'s own
#: "print list of available devices and exit" cannot be mistaken for a device section — the phrase
#: appears there mid-sentence, never as the whole opening of a line.
_DEVICE_HEADER = re.compile(r"^available\s+devices\s*:", re.IGNORECASE)

#: What a build with no devices prints in place of the list. ``(none)`` is what llama.cpp emits
#: today; the others are cheap insurance against a rewording, and getting this wrong is harmless in
#: one direction only — a phrase we fail to recognise leaves zero device lines, which this function
#: already reads as :data:`DEVICES_NONE`.
_DEVICE_NONE_MARKERS: Tuple[str, ...] = ("(none)", "none", "(no devices)", "no devices found")

#: Fragments that mean "this build does not accept that flag". They appear in the usage error an
#: older llama-server prints, which is a *different* answer from "no devices" and must never be
#: allowed to become one.
_FLAG_UNSUPPORTED_MARKERS: Tuple[str, ...] = (
    "invalid argument", "unknown argument", "unrecognized argument", "unrecognised argument",
    "unknown option", "invalid option", "error while handling argument",
)


@dataclass(frozen=True)
class Device:
    """One entry from ``--list-devices``: its backend-assigned id and the rest of the line.

    ``id`` is the token llama.cpp uses for ``--device`` (``CUDA0``, ``Vulkan0``, ``Metal0``,
    ``CPU``); ``name`` is everything after the colon, kept verbatim including the memory figures,
    because the point of showing it to a user is that they recognise their own card in it."""

    id: str = ""
    name: str = ""

    @property
    def is_accelerator(self) -> bool:
        """Is this a GPU/NPU rather than the CPU backend or a remote RPC worker?

        Decided on the id prefix (see :data:`NON_ACCELERATOR_DEVICE_IDS`) and not on the name,
        because the name is a marketing string from the driver and ``AMD Ryzen 7 with Radeon
        Graphics`` would defeat any keyword rule applied to it."""
        head = re.sub(r"\d+$", "", str(self.id or "").strip().lower())
        return bool(head) and head not in NON_ACCELERATOR_DEVICE_IDS

    def __str__(self) -> str:
        return f"{self.id}: {self.name}" if self.id and self.name else (self.name or self.id)


@dataclass(frozen=True)
class DeviceProbe:
    """What ``llama-server --list-devices`` said, in three states rather than two.

    The three-way split is the whole reason this type exists. "The binary listed no devices" and
    "the binary could not be asked" look identical to a caller that only gets a list back, and they
    call for opposite responses: the first is proof that a GPU build is not driving a GPU and should
    be replaced, the second is an old build that is very probably fine. Collapsing them either
    fails good installs or passes broken ones, and ForgeLoop has shipped the second bug — a CUDA
    build with no CUDA runtime beside it installed, verified, and reported success while
    ``--list-devices`` printed ``(none)``.

    ``state`` is one of :data:`DEVICES_LISTED`, :data:`DEVICES_NONE`, :data:`DEVICES_UNKNOWN`.
    ``raw`` is the probe's output, kept so an exception can quote what it actually saw."""

    state: str = DEVICES_UNKNOWN
    devices: Tuple[Device, ...] = ()
    raw: str = ""

    @property
    def accelerators(self) -> Tuple[Device, ...]:
        """The GPU-ish subset. This is what "can this build drive a GPU?" should be read from."""
        return tuple(d for d in self.devices if d.is_accelerator)

    @property
    def definitive_none(self) -> bool:
        """Did the build *say* it can see nothing? The only state a caller may treat as a denial."""
        return self.state == DEVICES_NONE

    @property
    def known(self) -> bool:
        """Did the build answer the question at all?"""
        return self.state != DEVICES_UNKNOWN

    def describe(self) -> str:
        """One human line: the devices, or why there are none. Never empty."""
        if self.state == DEVICES_LISTED:
            return ", ".join(str(d) for d in self.devices)
        if self.state == DEVICES_NONE:
            return "none — the build enumerated its devices and found zero"
        return "not reported (this build does not answer --list-devices)"


def parse_device_list(text: str) -> DeviceProbe:
    """Parse ``llama-server --list-devices`` output into a :class:`DeviceProbe`. PURE.

    The mechanism, and why each rule is where it is:

    * **The usage-error check runs first.** A build that predates the flag prints
      ``error: invalid argument: --list-devices`` followed by its whole usage text, and that usage
      text is long enough to contain almost any phrase you might key on. Recognising it up front is
      what keeps "this build cannot answer" from degrading into "this build answered zero".
    * **A device section starts at a line that BEGINS with ``Available devices:``.** Anchoring
      matters: ``--help`` contains the words "print list of available devices and exit" mid-line, so
      an unanchored search would find a device header inside help text and then report zero devices
      for a binary that was never asked.
    * **Everything between the header and the first blank or unindented line is the block.** Device
      lines are ``<id>: <description>``; a line that is one of :data:`_DEVICE_NONE_MARKERS` closes
      the block as an explicit zero. Backend chatter *above* the header (``ggml_cuda_init: ...``,
      ``ggml_vulkan: Found 1 devices``) is ignored entirely — it is written before enumeration and
      says what a backend tried, not what it found.
    * **A header with an empty block is :data:`DEVICES_NONE`, not unknown.** That is the case this
      function was written for. The binary got as far as printing the header, so it ran, it loaded
      what it could load, and its answer was nothing.

    The honest limit: a build could in principle print its device list under a different header, and
    this would report :data:`DEVICES_UNKNOWN` for a perfectly good install. That failure is the safe
    direction — unknown is treated leniently everywhere in this package — and it is why the raw text
    is carried along rather than discarded."""
    raw = str(text or "")
    low = raw.lower()
    if not raw.strip():
        return DeviceProbe(state=DEVICES_UNKNOWN, raw=raw)
    if any(marker in low for marker in _FLAG_UNSUPPORTED_MARKERS):
        return DeviceProbe(state=DEVICES_UNKNOWN, raw=raw)

    lines = raw.splitlines()
    header_at: Optional[int] = None
    for i, line in enumerate(lines):
        if _DEVICE_HEADER.match(line.strip()):
            header_at = i
            break
    if header_at is None:
        return DeviceProbe(state=DEVICES_UNKNOWN, raw=raw)

    devices: List[Device] = []
    for line in lines[header_at + 1:]:
        if not line.strip():
            break
        if line[:1] not in (" ", "\t"):
            break  # back at column zero: the device block ended and something else began
        stripped = line.strip()
        if stripped.lower() in _DEVICE_NONE_MARKERS:
            devices = []
            break
        m = _DEVICE_LINE.match(stripped)
        if m:
            devices.append(Device(id=m.group(1), name=m.group(2)))
        else:
            devices.append(Device(id="", name=stripped))
    if not devices:
        return DeviceProbe(state=DEVICES_NONE, raw=raw)
    return DeviceProbe(state=DEVICES_LISTED, devices=tuple(devices), raw=raw)


# =============================================================================================
# Failure classification — PURE
# =============================================================================================
#: (kind, patterns) in priority order. Order is load-bearing: a CUDA OOM also prints "failed to
#: load model" two lines later, so OOM must be tested before the generic load failure or every
#: recoverable OOM would be reported as an unrecoverable bad file.
_FAILURE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (KIND_PORT_IN_USE, (
        "address already in use",
        "failed to bind",
        "couldn't bind to server socket",
        "error while binding",
        "bind: permission denied",
        "wsaeaddrinuse",
        "only one usage of each socket address",
    )),
    (KIND_OOM, (
        "out of memory",
        "cudamalloc failed",
        "hipmalloc failed",
        "std::bad_alloc",
        "cannot allocate memory",
        "not enough memory",
        "insufficient memory",
        "failed to allocate compute buffers",
        "unable to allocate backend buffer",
        "failed to allocate buffer",
        "ggml_backend_alloc_ctx_tensors",
        "device memory allocation of",
    )),
    (KIND_UNKNOWN_ARCH, (
        "unknown model architecture",
        "unsupported model architecture",
        "unknown architecture",
        "error loading model architecture",
        "unsupported architecture",
    )),
    (KIND_UNSUPPORTED_QUANT, (
        "unsupported quantization",
        "unsupported quant",
        "unknown ftype",
        "invalid ftype",
        "unsupported ggml type",
        "unsupported file type",
        "requires a backend that supports",
        "quantization type not supported",
    )),
    (KIND_LOAD_FAILED, (
        "failed to load model",
        "error loading model",
        "unable to load model",
        "invalid model file",
        "wrong number of tensors",
        "tensor data is not within the file bounds",
        "invalid magic",
        "not a gguf file",
        "gguf_init_from_file failed",
        "failed to open gguf file",
        "missing tensor",
    )),
)


def classify_failure(text: str) -> str:
    """Map llama.cpp's dying words to a ``KIND_*`` constant. PURE, case-insensitive substrings.

    Why substrings and not regexes over a version-pinned message list: these strings come from
    ggml, from the CUDA/HIP/Metal runtimes, and from llama.cpp itself, and they are reworded
    without notice. A stable fragment ("out of memory") survives rewording; an exact message does
    not. The cost is the occasional misclassification, and the design absorbs it — every
    :class:`LaunchError` carries the raw log tail as well as the ``kind``, so a wrong ``kind``
    degrades the recovery ladder's next move but never hides the truth from the human.

    Returns :data:`~forgeloop.fleet.runtimes.base.KIND_UNKNOWN` when nothing matches. That is a
    normal answer, not a failure of this function.

    Relationship to ``forgeloop.fleet.recovery.classify_failure``: that one is the recovery
    ladder's classifier and splits finer (host OOM vs device OOM, missing file vs corrupt file)
    because the ladder responds differently to each. This one is the ADAPTER's coarse summary,
    kept dependency-free so ``runtimes`` can be imported and tested on its own. Both read the same
    log text, and the exception carries that text, so the ladder never has to trust this verdict —
    it re-reads the tail itself."""
    low = (text or "").lower()
    if not low.strip():
        return KIND_UNKNOWN
    for kind, patterns in _FAILURE_PATTERNS:
        for pat in patterns:
            if pat in low:
                return kind
    return KIND_UNKNOWN


# =============================================================================================
# Port selection
# =============================================================================================
#: host, port -> the port actually bound. Raises OSError if the port is unavailable. Injected in
#: tests so port selection can be exercised without touching a real socket.
Binder = Callable[[str, int], int]


def _default_bind(host: str, port: int) -> int:
    """Bind ``(host, port)``, read back the assigned port, close. ``port=0`` asks the OS to choose.

    ``SO_REUSEADDR`` is deliberately NOT set: the whole point is to learn whether a *different*
    process holds this port, and REUSEADDR on POSIX would let us bind next to a socket in
    TIME_WAIT and report free a port that llama-server may still fail on. Closing immediately
    leaves a race — another process can take the port between here and the server's bind — which is
    why :data:`~forgeloop.fleet.runtimes.base.KIND_PORT_IN_USE` exists as a recoverable launch
    failure rather than being treated as impossible."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, int(port)))
        return int(sock.getsockname()[1])


def port_is_free(port: int, host: str = DEFAULT_HOST, *, bind: Optional[Binder] = None) -> bool:
    """Can we bind ``port`` on ``host`` right now? Never raises."""
    binder = bind or _default_bind
    try:
        binder(host, int(port))
        return True
    except OSError:
        return False


def pick_port(preferred: int = DEFAULT_PORT, host: str = DEFAULT_HOST, *,
              bind: Optional[Binder] = None) -> int:
    """Return ``preferred`` if it is free, else an OS-assigned free port.

    Two-step on purpose. The preferred port is stable, so a user who launched the fleet yesterday
    finds the same URL today and any config they wrote by hand keeps working. But holding out for
    it would fail on the machine that is already running one — so the fallback binds
    ``127.0.0.1:0``, lets the kernel pick from the ephemeral range, and reads the choice back.

    Inherently racy (see :func:`_default_bind`): a port free at this instant can be taken before the
    server binds it. That race is handled at launch time by classification and retry, not by
    pretending it does not exist. Raises :class:`~forgeloop.fleet.types.FleetError` only if even
    the OS cannot supply a port, which means the network stack is unusable."""
    binder = bind or _default_bind
    p = int(preferred or 0)
    if p > 0:
        try:
            return int(binder(host, p))
        except OSError:
            pass
    try:
        return int(binder(host, 0))
    except OSError as exc:
        raise FleetError(f"could not obtain a free TCP port on {host}: {exc}") from exc


# =============================================================================================
# Binary discovery
# =============================================================================================
def _expand_dirs(env: Mapping[str, str]) -> List[Path]:
    """Platform-appropriate install directories with %VARS% / ~ expanded. Never raises."""
    if sys.platform.startswith("win"):
        raw = _COMMON_DIRS_WINDOWS
    elif sys.platform == "darwin":
        raw = _COMMON_DIRS_DARWIN
    else:
        raw = _COMMON_DIRS_POSIX
    out: List[Path] = [fleet_home() / "bin"]  # where a future `forgeloop fleet install` would put it
    for entry in raw:
        text = entry
        for name, value in env.items():
            text = text.replace(f"%{name}%", value)
        if "%" in text:
            continue  # an unexpanded variable means the dir does not apply to this machine
        try:
            out.append(Path(text).expanduser())
        except (OSError, RuntimeError):
            continue
    return out


def _is_executable_file(path: Path) -> bool:
    """Is this a file we could actually run? ``os.access(X_OK)`` is meaningless on Windows, where
    every readable file reports executable, so there we accept any existing file and let the spawn
    fail loudly if it is not really a program."""
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    if os.name == "nt":
        return True
    return os.access(str(path), os.X_OK)


def find_binary(
    *,
    env: Optional[Mapping[str, str]] = None,
    which: Optional[Callable[[str], Optional[str]]] = None,
    is_exe: Optional[Callable[[Path], bool]] = None,
) -> Tuple[Optional[str], List[str]]:
    """Locate ``llama-server``. Returns ``(path_or_None, searched_locations)``.

    Search order, and why the environment variable comes FIRST — note this differs from a casual
    reading of "PATH, then the env var". :data:`BINARY_ENV_VAR` is an explicit user override, and an
    override that loses to whatever happens to be on PATH is not an override. The concrete case:
    a user has a distro ``llama-server`` (CPU-only, six months old) on PATH and a CUDA build they
    compiled in ``~/src/llama.cpp``. Pointing ``FORGELOOP_LLAMA_SERVER`` at the CUDA build must
    work; if PATH won, the variable would be unusable exactly when it is needed.

      1. ``$FORGELOOP_LLAMA_SERVER`` — explicit, wins outright. If it is set and wrong, that is
         reported as a searched-and-missing location rather than silently ignored, because a typo'd
         override that quietly falls through to a different binary is a debugging nightmare.
      2. PATH, newest binary name first (``llama-server`` before the legacy ``server``).
      3. Common install directories for this platform, plus ``~/.forgeloop/fleet/bin``.

    ``searched`` is returned so :meth:`LlamaCppAdapter.detect` can put the actual list into
    ``RuntimeProfile.notes`` — "not found" is only actionable if the user can see where we looked.
    Note that ``server`` on PATH is matched by name only; a machine with an unrelated program
    called ``server`` on PATH would be mis-detected, which the version probe then catches (the
    banner will not parse and no llama.cpp flags will be found)."""
    environ = env if env is not None else os.environ
    which_fn = which or shutil.which
    exe_fn = is_exe or _is_executable_file
    searched: List[str] = []

    override = (environ.get(BINARY_ENV_VAR) or "").strip().strip('"')
    if override:
        cand = Path(override).expanduser()
        searched.append(f"{BINARY_ENV_VAR}={override}")
        if exe_fn(cand):
            return str(cand), searched
        # Also accept a DIRECTORY in the override — a natural thing for a user to set.
        for name in BINARY_NAMES:
            sub = cand / name
            if exe_fn(sub):
                return str(sub), searched

    for name in BINARY_NAMES:
        searched.append(f"PATH:{name}")
        found = which_fn(name)
        if found:
            return str(found), searched

    for directory in _expand_dirs(environ):
        for name in BINARY_NAMES:
            cand = directory / name
            searched.append(str(cand))
            if exe_fn(cand):
                return str(cand), searched

    return None, searched


# =============================================================================================
# Command building — PURE
# =============================================================================================
#: ``extra`` keys with a defined meaning. Anything else in ``extra`` that starts with ``-`` is
#: passed through as a literal flag (still gated on capabilities); anything else is ignored with a
#: note, because silently dropping a key the user set is how "why is my setting doing nothing?"
#: bug reports are born.
RESERVED_EXTRA_KEYS: Tuple[str, ...] = ("alias", "split_mode", "parallel", "jinja", "fit", "webui")

#: Batch-15 ``extra`` keys that :func:`build_argv` emits from an EXPLICIT rule and must therefore
#: skip in the generic passthrough at the bottom of the function.
#:
#: Both spelling families appear here on purpose. The dashed ones are what
#: :meth:`forgeloop.fleet.placement.MoePlacement.extra_flags`,
#: :meth:`forgeloop.fleet.promptcache.PromptCacheConfig.extra_flags` and
#: :meth:`forgeloop.fleet.speculative.SpecConfig.extra_flags` actually produce; the bare ones are
#: the older, flag-spelling-agnostic form (``candidates._build`` has emitted ``cpu_moe`` since Batch
#: 12) which the passthrough could only ever discard with an "unrecognised extra key" note, because
#: a key that does not start with ``-`` is not a flag. Recognising them here is what turns that
#: silent discard into an actual ``--cpu-moe`` on the command line.
BATCH15_EXTRA_KEYS: Tuple[str, ...] = (
    "cpu_moe", "cpu-moe", "cmoe", "n_cpu_moe", "n-cpu-moe", "ncmoe",
    "override_tensor", "override-tensor", "ot", "no_kv_offload", "no-kv-offload", "nkvo",
    "--cpu-moe", "--cmoe", "--n-cpu-moe", "--ncmoe", "-ot", "--override-tensor",
    "--no-kv-offload", "-nkvo",
    "--cache-reuse", "--slot-save-path",
    "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
)

#: :data:`BATCH15_EXTRA_KEYS` as the normalised forms the rules above actually match, so membership
#: is decided the same way :func:`_extra_value` decides it. The literal tuple stays because it is
#: part of this module's published surface and the tests read it; this is what the passthrough uses.
#:
#: Keeping the two in step matters in one specific direction: a key an explicit rule CAN read but
#: the passthrough does not skip is emitted twice, once correctly and once as a bare flag the build
#: has never heard of.
_BATCH15_NORMALISED: frozenset = frozenset(_normalize_extra_key(k) for k in BATCH15_EXTRA_KEYS)

#: Speculative-decoding flag spellings from the PREVIOUS generation of llama.cpp, which this builder
#: must never put on a command line.
#:
#: The verified fact behind the list: on the build installed on the ForgeLoop development machine
#: (b10588, CUDA) ``--draft-max`` and ``--draft-min`` are GONE, and passing one is a hard argument
#: error rather than a warning — the server does not start. The remaining entries are
#: same-generation spellings listed for symmetry.
#:
#: Two guards, because one of them is untestable on its own. First, none of these appears in any
#: spelling tuple in this module, so no rule can emit one. Second, a config that carries one in
#: ``extra`` has it DROPPED with a reason rather than passed through — which is the case that
#: actually happens, since ``extra`` is where a hand-written or copied configuration would put it.
#: Mirrors :data:`forgeloop.fleet.speculative.RETIRED_SPEC_FLAGS`; the two are asserted equal by
#: ``tests/test_fleet_batch15_wiring.py`` so they cannot drift apart.
RETIRED_SPEC_FLAGS: Tuple[str, ...] = (
    "--draft", "--draft-n", "--draft-max", "--draft-min", "--draft-p-min",
)

_TRUTHY = {"1", "true", "yes", "on", "enable", "enabled"}
_FALSEY = {"0", "false", "no", "off", "disable", "disabled"}


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    """Parse an ``extra`` string as a boolean; unparseable values take ``default``."""
    if value is None:
        return default
    v = str(value).strip().lower()
    if v in _TRUTHY:
        return True
    if v in _FALSEY:
        return False
    return default


def _extra_value(config: InferenceConfig, *names: str) -> str:
    """First non-empty value in ``config.extra`` under any spelling of any of ``names``.

    Delegates the spelling question to :func:`forgeloop.fleet.memory.normalize_extra_key`, which is
    the one place in the package that decides what "the same key" means (leading dashes stripped,
    underscores folded to dashes, lowercased). Returns ``""`` when nothing matched, which is also
    what an explicitly empty value returns — for the flags this helper serves (all of which take an
    argument) an empty value carries no instruction, and emitting a valued flag with no value would
    be an argument-parsing error at launch.

    **Why the private spelling loop this replaced was a bug and not a style question.** It tried
    each name with ``_``/``-`` swapped and nothing else, so it matched exactly the spellings it was
    handed. :mod:`forgeloop.fleet.memory` reads the SAME keys through
    :data:`~forgeloop.fleet.memory.N_CPU_MOE_KEYS` (``n_cpu_moe``, ``ncmoe``) and
    :data:`~forgeloop.fleet.memory.CPU_MOE_KEYS` (``cpu_moe``, ``cmoe``). A configuration carrying
    the short spelling ``ncmoe`` was therefore sized by the estimator as an expert-offload placement
    (3.9 GB of VRAM) and launched by this function without the flag — 17 GiB of weights onto a 6 GB
    card, an out-of-memory at load, and nothing anywhere saying the two had disagreed. Sharing the
    normaliser is what makes that class of divergence unrepresentable."""
    wanted = {_normalize_extra_key(n) for n in names}
    for key, raw in config.extra.items():
        if _normalize_extra_key(key) in wanted:
            value = str(raw).strip()
            if value:
                return value
    return ""


def _extra_bool(config: InferenceConfig, *names: str) -> bool:
    """Is one of these BOOLEAN switches asked for in ``config.extra``?

    Present-with-an-empty-value means True: that is the convention ``extra`` already uses for a bare
    switch (see :meth:`forgeloop.fleet.placement.MoePlacement.extra_flags`, which stores
    ``{"--cpu-moe": ""}``). An explicitly falsey value (``0``/``false``/``no``/``off``) means False,
    so a configuration can turn one back OFF without deleting the key — which matters because
    ``extra`` is part of :meth:`~forgeloop.fleet.types.InferenceConfig.key` and deleting a key and
    setting it to ``0`` are different configurations with different benchmark identities.

    Deliberately the same reading as :func:`forgeloop.fleet.placement.no_kv_offload_requested` and
    :func:`forgeloop.fleet.memory.extra_flag`, and now through the same normaliser as both — see
    :func:`_extra_value` for the divergence that made sharing it necessary. If the three disagreed,
    the estimator would size a KV cache the launcher did not ask for, which surfaces as an
    out-of-memory at launch and as nothing at all before it."""
    wanted = {_normalize_extra_key(n) for n in names}
    for key, raw in config.extra.items():
        if _normalize_extra_key(key) in wanted:
            return _as_bool(str(raw).strip() or "1", default=True)
    return False


@dataclass
class BuildResult:
    """An argv, plus an honest account of what could not be expressed on this build.

    ``dropped`` is the whole reason this is a dataclass and not a bare list. Every entry is a flag
    the configuration asked for and this llama.cpp build does not accept, phrased for a human. The
    CLI surfaces it verbatim, because the alternative — silently launching without flash attention
    — produces a server that is half the expected speed with no explanation, and the user blames
    the model.

    ``notes`` is for things that are not drops: a security-relevant host override, a fallback to
    the baseline flag set, an ``extra`` key we did not recognise."""

    argv: List[str] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_command(self) -> str:
        """The argv as a copy-pasteable shell line (quoting only what needs it)."""
        out: List[str] = []
        for token in self.argv:
            out.append(f'"{token}"' if (" " in token or "\t" in token) else token)
        return " ".join(out)


def build_argv(
    config: InferenceConfig,
    caps: Optional[HelpCapabilities] = None,
    *,
    binary: str = "llama-server",
    api_key_file: Optional[PathLike] = None,
) -> BuildResult:
    """Translate an :class:`InferenceConfig` into a llama-server argv, gated on ``caps``. PURE.

    **The invariant this function exists to hold: a flag absent from ``caps.flags`` is never
    emitted.** Instead it lands in ``BuildResult.dropped`` with a reason. The single exception is
    ``--model``, which is emitted even if the capability set does not list it — a llama-server with
    no ``--model`` is not a llama-server, so its absence means the help parse failed, and refusing
    to build a command in that case would be worse than trying.

    Emission order is fixed (identity flags, placement, sizing, offload, cache, memory, extras) so
    that two runs of the same config produce byte-identical argv. Determinism here is not cosmetic:
    the argv is echoed to the user, written to the launch log, and compared in tests.

    A few decisions worth stating, since they are choices and not deductions:

    * ``--n-gpu-layers`` is emitted **even when it is 0**. Recent llama.cpp builds default to
      offloading as much as fits rather than to CPU-only, so omitting the flag on a CPU_RAM
      configuration would silently hand the GPU work the planner explicitly decided against.
    * ``--cache-type-k/v`` are emitted only when they differ from ``f16``. Emitting the default
      would be harmless on new builds and is a risk on old ones, and the fleet gains nothing.
    * A quantized **V** cache additionally requires flash attention in llama.cpp. When the config
      asks for one without the other, ``--cache-type-v`` is dropped with that reason rather than
      producing a server that refuses to load — this is the one place the builder overrides the
      planner, and it does so loudly.
    * ``--jinja`` is opt-in via ``extra["jinja"]``, never automatic. It changes which chat template
      the model uses, which changes model behaviour; that is the planner's call to make, not the
      command builder's.
    * ``--fit`` (newer builds' automatic layer sizing) is turned **off** when the build accepts a
      value for it, because the fleet has already computed a layer count from a memory estimate and
      an auto-fitter silently overriding it would make every prediction in the plan wrong.

    **Batch 15 — five levers, all gated the same way, none of them special.** Expert placement
    (``--cpu-moe`` / ``--n-cpu-moe`` / ``-ot``), the host-resident KV cache (``--no-kv-offload``),
    the prompt cache (``--cache-reuse``, ``--slot-save-path``) and speculative decoding
    (``-md``/``--spec-draft-model`` plus ``--spec-draft-n-max``/``-n-min``/``-p-min``) are read out
    of ``extra`` — where :mod:`forgeloop.fleet.placement`, :mod:`forgeloop.fleet.promptcache` and
    :mod:`forgeloop.fleet.speculative` put them — and emitted from explicit rules rather than
    through the generic passthrough. The rules exist for two reasons the passthrough cannot serve:
    a flag with several spellings needs ``caps.spelling()`` to pick the one THIS build knows
    (``--override-tensor`` vs ``-ot``, ``--no-kv-offload`` vs ``-nkvo``), and a dropped flag here
    deserves a message about what is lost — "a mixture-of-experts larger than this card's VRAM will
    not start" is actionable in a way that "this build's --help does not list this flag" is not.
    Exactly one expert-placement flag is emitted even if ``extra`` carries several, in the order the
    solver prefers them, so a command line can never contain two contradictory placements.

    **The retired speculative spellings can never come out of here.** ``--draft``, ``--draft-n``,
    ``--draft-max``, ``--draft-min`` and ``--draft-p-min`` (:data:`RETIRED_SPEC_FLAGS`) appear in no
    spelling tuple in this module, and one arriving through ``extra`` is DROPPED with that reason
    rather than passed through — on current builds passing one is a hard argument error and the
    server never starts, so "the help text did not list it" is the wrong diagnosis and silence is
    the wrong behaviour.

    **``api_key_file`` — the upstream's own lock, and why it is the SECOND one.** When a path is
    given, ``--api-key-file <path>`` is emitted (gated on ``caps`` like everything else) and
    llama-server then refuses every request that does not present one of the keys in that file.
    ``--api-key KEY`` is never emitted and cannot be reached through ``extra`` either — see
    :data:`API_KEY_FLAG` for why a command line is a public place.

    What this buys, stated exactly: **it protects the upstream even if the ForgeLoop gateway is
    bypassed.** The gateway binds the port clients use; llama-server binds loopback behind it. Any
    other process on this machine can connect to that loopback port directly, and without this flag
    it can spend the GPU and read whatever the model is asked, with no credential at all. With it,
    that process is refused too.

    What it does **not** buy, and why the gateway remains the primary lock: llama-server reads this
    file **once, at startup**. A key revoked in ForgeLoop's keystore stops working at the gateway on
    the very next request and keeps working against llama-server until the server is restarted. Two
    layers, different revocation latencies, and the fast one in front. It also cannot speak the
    Anthropic shape, cannot report which key was used, and cannot count anything — all of which are
    the gateway's job. Treat this as a bolt on the back door, not as the front door.

    Raises :class:`~forgeloop.fleet.types.FleetError` only for a config that cannot mean anything —
    an empty ``model_path``."""
    if not str(config.model_path or "").strip():
        raise FleetError("build_argv: config.model_path is empty; there is nothing to serve")

    caps = caps or HelpCapabilities.baseline()
    res = BuildResult(argv=[str(binary)])
    if not caps.known:
        caps = HelpCapabilities.baseline(version=caps.version)
        res.notes.append(
            "could not read this build's --help; using the conservative baseline flag set "
            "(tuning flags such as flash attention and KV quantization are not used)"
        )

    def want(names: Sequence[str], value: Optional[Any] = None, *, why: str = "") -> bool:
        """Emit the first supported spelling of ``names``, or record a drop. Returns whether emitted."""
        spell = caps.spelling(*names)
        if spell is None:
            label = names[0] if value is None else f"{names[0]} {value}"
            reason = why or "this llama.cpp build's --help does not list it"
            res.dropped.append(f"{label} ({reason})")
            return False
        res.argv.append(spell)
        if value is not None:
            res.argv.append(str(value))
        return True

    # -- identity ------------------------------------------------------------------------------
    model_spelling = caps.spelling("--model", "-m")
    if model_spelling is None:
        model_spelling = "--model"
        res.notes.append(
            "this build's --help did not list --model; emitting it anyway (a llama-server without "
            "--model does not exist, so the help parse is the thing that is wrong)"
        )
    res.argv += [model_spelling, str(config.model_path)]

    alias = str(config.extra.get("alias") or "").strip() or Path(str(config.model_path)).stem
    if alias:
        want(("--alias",), alias)

    # -- placement -----------------------------------------------------------------------------
    host = str(config.host or DEFAULT_HOST)
    want(("--host",), host)
    if not _is_loopback(host):
        res.notes.append(
            f"host {host} is not a loopback address: llama-server has NO authentication, so this "
            f"publishes an open model endpoint to every host that can reach {host}. ForgeLoop only "
            f"does this because the configuration explicitly asked for it."
        )
    if int(config.port or 0) > 0:
        want(("--port",), int(config.port))

    # -- upstream authentication ---------------------------------------------------------------
    # Emitted here, right after the address it protects, so the argv reads in the order a reviewer
    # asks the questions: where does this listen, and who may talk to it.
    if api_key_file is not None:
        want((API_KEY_FLAG,), str(api_key_file),
             why="this llama.cpp build's --help does not list --api-key-file, so the model server "
                 "itself cannot be locked and will answer ANY request that reaches its loopback "
                 "port. ForgeLoop's gateway is then the only lock, and it only covers the port it "
                 "binds — another process on this machine can still talk to llama-server directly")

    # -- sizing --------------------------------------------------------------------------------
    if int(config.context or 0) > 0:
        want(("--ctx-size", "-c"), int(config.context))

    # Always emitted (see the docstring): recent builds auto-offload when it is absent.
    want(("--n-gpu-layers", "-ngl"), int(config.gpu_layers or 0))

    split_mode = str(config.extra.get("split_mode") or "").strip()
    if split_mode:
        want(("--split-mode", "-sm"), split_mode)

    if config.tensor_split:
        want(("--tensor-split", "-ts"), ",".join(f"{float(x):g}" for x in config.tensor_split),
             why="this build cannot split a model across GPUs; it will use the default device")

    if int(config.threads or 0) > 0:
        want(("--threads", "-t"), int(config.threads))
    if int(config.batch or 0) > 0:
        want(("--batch-size", "-b"), int(config.batch))
    if int(config.ubatch or 0) > 0:
        want(("--ubatch-size", "-ub"), int(config.ubatch))

    # -- expert placement (Batch 15) ------------------------------------------------------------
    # Emitted here, immediately after -ngl, because it is the same question: -ngl says how many
    # LAYERS are on the device and these say which TENSORS inside them are not. Exactly one of the
    # three is emitted, in the order the placement solver prefers them, so an `extra` that somehow
    # carries two cannot produce a command line with contradictory placements. Every one is gated on
    # the build's own --help like every other flag: on a build without them a 17 GiB mixture-of-
    # experts on a 6 GB card is not merely slower, it does not start, so the drop message says that
    # rather than being one more line of noise.
    n_cpu_moe = _extra_value(config, "--n-cpu-moe", "n_cpu_moe", "ncmoe")
    override_tensor = _extra_value(config, "-ot", "--override-tensor", "override_tensor")
    if n_cpu_moe:
        want(("--n-cpu-moe",), n_cpu_moe,
             why="this llama.cpp build cannot keep the experts of only the first N layers in host "
                 "RAM. If --cpu-moe is present ForgeLoop's planner would have chosen it instead; "
                 "without either, a mixture-of-experts larger than this card's VRAM will not start")
    elif override_tensor:
        want(("--override-tensor", "-ot"), override_tensor,
             why="this llama.cpp build has no per-tensor placement override, so the expert tensors "
                 "cannot be pinned to host memory and the model will try to load entirely onto the "
                 "device")
    elif _extra_bool(config, "--cpu-moe", "cpu_moe", "cmoe"):
        want(("--cpu-moe",),
             why="this llama.cpp build cannot move the routed experts to host RAM. On a card too "
                 "small for the whole model that is the difference between a server that runs and "
                 "one that will not start at all")

    # -- KV cache ------------------------------------------------------------------------------
    ctk = str(config.cache_type_k or "f16").strip()
    ctv = str(config.cache_type_v or "f16").strip()
    if ctk and ctk != "f16":
        want(("--cache-type-k", "-ctk"), ctk,
             why="this build cannot quantize the K cache; it will use f16, which needs more memory "
                 "than the plan assumed")
    if ctv and ctv != "f16":
        if not config.flash_attn:
            res.dropped.append(
                f"--cache-type-v {ctv} (llama.cpp requires flash attention for a quantized V cache; "
                f"this configuration has flash_attn disabled, and emitting it would make the server "
                f"refuse to load)"
            )
        else:
            want(("--cache-type-v", "-ctv"), ctv,
                 why="this build cannot quantize the V cache; it will use f16")

    # Whole KV cache in host RAM. A trade, not a saving: it frees VRAM that can hold weights and
    # pays for it in attention traffic across the host bus on every token. ForgeLoop only asks for
    # it when forgeloop.fleet.placement.kv_offload_decision proved the freed VRAM converts into more
    # device-resident expert layers, so a build that cannot express it loses the weights, not just
    # the flag.
    if _extra_bool(config, "--no-kv-offload", "no_kv_offload", "nkvo"):
        want(("--no-kv-offload", "-nkvo"),
             why="this llama.cpp build cannot keep the KV cache in host RAM, so the VRAM the plan "
                 "intended to spend on expert layers will be held by the cache instead")

    # -- attention -----------------------------------------------------------------------------
    if config.flash_attn:
        spell = caps.spelling("--flash-attn", "-fa")
        if spell is None:
            res.dropped.append(
                "--flash-attn (this llama.cpp build does not support flash attention; memory use "
                "will be higher and long-context prefill slower than the plan predicted)"
            )
        elif caps.takes_value(spell):
            # Newer builds: --flash-attn on|off|auto. Older ones: a bare switch. Detected, not
            # guessed — the help text prints a placeholder for the valued form and nothing for the
            # switch, which is exactly the difference we read here.
            res.argv += [spell, "on"]
        else:
            res.argv.append(spell)

    # -- memory residency ----------------------------------------------------------------------
    if not config.mmap:
        want(("--no-mmap",), why="this build has no --no-mmap; the model will be memory-mapped")
    if config.mlock:
        want(("--mlock",), why="this build has no --mlock; pages may be evicted under pressure")

    # -- serving -------------------------------------------------------------------------------
    parallel = str(config.extra.get("parallel") or "").strip()
    if parallel:
        want(("--parallel", "-np"), parallel,
             why="this build has no --parallel, so it serves one sequence at a time; a plan that "
                 "sized several slots will get one, and its aggregate --ctx-size then belongs "
                 "entirely to that one slot")

    # -- prompt cache (Batch 15) ----------------------------------------------------------------
    # Both come from forgeloop.fleet.promptcache. --cache-reuse is a THROUGHPUT optimisation (it
    # recovers cached KV by shifting it to a new position and re-applying the positional rotation),
    # and --slot-save-path only EXPOSES the save/restore endpoints — a client still has to call
    # them. Neither is emitted unless the planner asked for it, and a build without them drops the
    # flag with a reason rather than failing to start.
    cache_reuse = _extra_value(config, "--cache-reuse")
    if cache_reuse:
        want(("--cache-reuse",), cache_reuse,
             why="this llama.cpp build cannot recover a cached prefix that has moved position, so "
                 "a prompt whose middle changed is re-prefilled from the first difference")
    slot_save_path = _extra_value(config, "--slot-save-path")
    if slot_save_path:
        want(("--slot-save-path",), slot_save_path,
             why="this llama.cpp build exposes no slot save/restore endpoints, so a cached prefix "
                 "cannot outlive the server and will be re-earned from zero after a restart")

    # -- speculative decoding (Batch 15) --------------------------------------------------------
    # `-md` is the spelling every generation of the flag shares and is listed first for that reason;
    # `--spec-draft-model` is the current long form and is verified present on b10588. The RETIRED
    # spellings are deliberately absent from this tuple and are additionally refused in the
    # passthrough below - see RETIRED_SPEC_FLAGS.
    if config.draft_model:
        want(("-md", "--spec-draft-model", "--draft-model", "--model-draft"), str(config.draft_model),
             why="this build does not support speculative decoding; the draft model is ignored")
        for flag in ("--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min"):
            value = _extra_value(config, flag)
            if value:
                want((flag,), value,
                     why="this llama.cpp build does not take this speculative-decoding tuning "
                         "flag, so the draft length is whatever the build defaults to rather than "
                         "the length ForgeLoop solved for")

    if _as_bool(config.extra.get("jinja"), default=False):
        want(("--jinja",),
             why="this build has no --jinja; the model's embedded chat template will not be used")

    # Auto-fit off: the fleet sized the offload itself and an auto-fitter would silently override
    # it. Only meaningful when the flag takes a value; a bare --fit switch can only turn fitting ON,
    # so the correct action for a bare switch is to not pass it.
    if caps.has("--fit"):
        fit_value = str(config.extra.get("fit") or "").strip()
        spell = "--fit"
        if fit_value:
            res.argv += [spell, fit_value]
        elif caps.takes_value(spell):
            res.argv += [spell, "off"]
            res.notes.append(
                "this build supports automatic layer fitting (--fit); ForgeLoop disables it because "
                "it has already computed --n-gpu-layers from a memory estimate"
            )

    # The web UI costs memory and serves a browser interface on a port the fleet opened for agents.
    if _as_bool(config.extra.get("webui"), default=False) is False and caps.has("--no-webui"):
        res.argv.append("--no-webui")
    if caps.has("--metrics"):
        res.argv.append("--metrics")

    # -- passthrough ---------------------------------------------------------------------------
    for key in sorted(config.extra):
        if key in RESERVED_EXTRA_KEYS or _normalize_extra_key(key) in _BATCH15_NORMALISED:
            continue
        value = str(config.extra[key])
        if key in RETIRED_SPEC_FLAGS:
            # Not "unsupported on this build" — REFUSED, on every build. On the installed b10588
            # these are a hard argument error and the server never starts, and a capability probe
            # cannot save a configuration that names one because a flag the help text does not list
            # is exactly what would be dropped silently on some other build and accepted on a third.
            res.dropped.append(
                f"{key} (ForgeLoop never emits the retired speculative-decoding flag spellings "
                f"{', '.join(RETIRED_SPEC_FLAGS)}: on current llama.cpp builds passing one is a "
                f"hard argument error and the server does not start. The current spellings are "
                f"-md/--spec-draft-model and --spec-draft-n-max/--spec-draft-n-min/"
                f"--spec-draft-p-min)"
            )
        elif key in res.argv:
            # Already emitted by a rule above (e.g. --metrics). Emitting it twice is at best noise
            # and at worst an argument-parsing error, so the rule wins and the user is told.
            res.notes.append(f"extra key {key!r} was ignored: ForgeLoop already sets it")
        elif _is_credential_flag(key):
            res.dropped.append(
                f"{key} (ForgeLoop does not put credentials on a command line: the argv of a "
                f"running process is readable by every other process of this user, and it is also "
                f"written verbatim into the launch log. Use install_api_key_file() and pass "
                f"api_key_file= to LlamaCppAdapter.launch(), which puts the secret in a 0600 "
                f"{API_KEY_FLAG} instead)"
            )
        elif key.startswith("-"):
            want((key,), value if value else None,
                 why="this build's --help does not list this flag, which was passed through "
                     "`extra` in the configuration")
        else:
            res.notes.append(f"ignored unrecognised extra key {key!r} (flags must start with '-')")

    return res


def _is_loopback(host: str) -> bool:
    """Is ``host`` a loopback / this-machine-only address? Conservative: unknown names are NOT.

    Used only to decide whether to warn, so being wrong in the cautious direction costs a note and
    nothing else. ``::`` and ``0.0.0.0`` are explicitly not loopback — they are the addresses that
    publish the server to the network, which is precisely what we warn about."""
    h = str(host or "").strip().strip("[]").lower()
    if h in ("127.0.0.1", "::1", "localhost"):
        return True
    return h.startswith("127.")


def _is_credential_flag(flag: str) -> bool:
    """Would passing this flag through ``extra`` put a secret on the command line?

    Delegates to :func:`forgeloop.fleet.security.is_credential_like`, which owns the fleet's ONE
    list of credential-shaped names (``TOKEN``, ``SECRET``, ``API_KEY``, ``AUTH`` ... plus the
    vendor prefixes). A second list here would drift from that one within a release, and the entry
    that goes missing is always the interesting one.

    The only work done here is spelling: that list is written for environment variables
    (``HF_TOKEN``), so a flag is normalised to the same shape first — leading dashes stripped,
    hyphens to underscores — which is what turns ``--api-key`` into ``API_KEY`` and gets it caught.

    Deliberately over-broad in one visible way: ``--api-key-file`` is a *path*, not a secret, and it
    matches too. That is the right answer anyway. The path must be one ForgeLoop wrote, holds for
    the life of the launch and deletes afterwards; a path pasted into ``extra`` outlives the launch
    inside a persisted :class:`~forgeloop.fleet.types.InferenceConfig` (the autotuner writes winners
    to disk), and a relaunch six weeks later would point llama-server at a file that no longer
    exists. ``api_key_file=`` on :meth:`LlamaCppAdapter.launch`, with the path from
    :func:`install_api_key_file`, is the supported route and has an owner for the whole lifetime."""
    from forgeloop.fleet.security import is_credential_like

    normalized = str(flag or "").lstrip("-").replace("-", "_")
    return bool(normalized) and is_credential_like(normalized)


# =============================================================================================
# The upstream's own key file
# =============================================================================================
def api_key_file_path(key_id: str, *, root: Optional[Path] = None) -> Path:
    """Where the ``--api-key-file`` for a launch holding key ``key_id`` goes. Creates the directory.

    ``key_id`` is the key's PUBLIC id (:func:`forgeloop.fleet.keys.key_id_for`) — a hash of the
    digest, safe to print, and not usable to authenticate. Naming the file after it makes the path
    deterministic for a given key, which is what lets a test with an injected rng assert on an exact
    path, and it keeps two sessions that legitimately share a key on one file instead of two.

    The cost of that sharing, stated because it is a real edge: if two sessions really do hold the
    same key, the first to stop deletes the file, and a *relaunch* in the second (a recovery retry,
    a tuned winner) then refuses to start because its key file is gone. Reaching that state needs
    either an injected rng that returns a constant or a 2^-256 collision, so it is a footnote rather
    than a hazard — but it is why the id and not a random suffix names the file, and it is the
    behaviour to expect if you pin the rng in production.

    Non-identifier characters are stripped rather than trusted: this function is the boundary
    between an id (which today can only be hex, but arrives as a string) and a filesystem path, and
    an id containing ``..`` or a separator must not be able to choose where the file lands."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "", str(key_id or ""))[:32] or "session"
    directory = Path(root) if root is not None else fleet_cache_dir(API_KEY_DIR)
    return directory / f"{API_KEY_FILE_PREFIX}{safe}{API_KEY_FILE_SUFFIX}"


def install_api_key_file(plaintexts: Sequence[str], *, key_id: str,
                         root: Optional[Path] = None) -> Path:
    """Write ``plaintexts`` where llama-server can read them, 0600, and return the path.

    Two lines of code and a deliberate seam. The **format** and the **permissions** belong to
    :func:`forgeloop.fleet.keys.write_api_key_file`, which knows llama.cpp's ``std::getline``
    parser verbatim (``#`` only at column zero, LF endings, empty file means *no authentication*
    and is therefore refused) and writes atomically at 0600 inside a 0700 directory. The **location**
    belongs here, because ``--api-key-file`` is this runtime's flag.

    Whoever calls this owns the deletion. The file holds plaintext keys, and it exists only so a
    child process can read it once at startup; :func:`remove_api_key_file` is the other half and
    :meth:`forgeloop.fleet.session.Session.stop` is where the pair is closed for a session.

    Raises :class:`~forgeloop.fleet.keys.KeyStoreError` (a
    :class:`~forgeloop.fleet.types.FleetError`) for an empty list or a key that cannot be written
    one-per-line."""
    from forgeloop.fleet.keys import write_api_key_file

    return write_api_key_file(list(plaintexts), api_key_file_path(key_id, root=root))


def remove_api_key_file(path: Optional[PathLike]) -> bool:
    """Delete a key file. Returns whether it is gone. **Never raises** — it runs in ``finally``.

    Idempotent: a file that was never written, or was already removed, is a success. The only
    failure this can report is a real one (a lock, a permission), and it reports it as ``False``
    plus a warning in the log rather than as an exception, because the caller is by then either
    shutting down or handling a launch failure and must not have that replaced by a second error
    about a temporary file.

    Deleting is best-effort in a way worth stating plainly: ``unlink`` removes the directory entry,
    it does not scrub the bytes, and on a copy-on-write or journalling filesystem (or an SSD's
    remapped blocks) the contents may survive on the media until they are overwritten. The
    mitigation that does not depend on the filesystem is the one the keystore already uses — the key
    in that file is one ForgeLoop minted for this session, and revoking it makes the recovered bytes
    worthless."""
    if path is None:
        return True
    target = Path(path)
    try:
        target.unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:  # pragma: no cover - permissions / a lock on Windows
        LOG.warning("llamacpp: could not remove the api key file %s (%s); it holds plaintext keys "
                    "for a server that is no longer running — delete it by hand", target, exc)
        return False
    return True


def sweep_api_key_files(*, keep: Optional[PathLike] = None, root: Optional[Path] = None,
                        older_than_s: float = STALE_API_KEY_FILE_S,
                        now: Optional[float] = None) -> List[Path]:
    """Delete abandoned ``--api-key-file``\\ s in the run directory. Returns what went. Never raises.

    **The hole this closes.** :func:`remove_api_key_file` is called from
    :meth:`forgeloop.fleet.session.Session.stop` and from ``start()``'s failure paths, which covers
    every *orderly* end. Nothing covers a disorderly one — ``taskkill /F``, a power cut, an OOM
    killer, a bluescreen — and after one of those a file of **plaintext keys for a server that no
    longer exists** stays in ``<fleet cache>/run/`` forever. Nothing swept it: it is deliberately
    outside :data:`forgeloop.fleet.cache.SUBDIRS`, so ``fleet cache clear`` does not touch it
    either. Verified by killing a live ``fleet serve`` process tree: the file was still there, and
    still readable, after the model, the gateway and the CLI were all gone.

    Every session mints its **own** upstream key (see
    :func:`forgeloop.fleet.session._install_upstream_lock`), so a file here belongs to exactly one
    launch and to no other, and one belonging to a launch that has ended is pure residue.

    **Why an age threshold rather than "delete everything but mine".** Two ForgeLoop sessions can
    legitimately run at once, and the second one's file is not garbage merely because this one did
    not write it. There is no portable, stdlib-only way to ask which process holds a file, so the
    conservative proxy is time: :data:`STALE_API_KEY_FILE_S` is far longer than any launch, recovery
    ladder or autotune cycle takes to *write* its file, and a live session's file is rewritten
    whenever it relaunches. A session that has been up longer than that and then relaunches would
    find its file gone and refuse to start — see :meth:`LlamaCppAdapter.launch`, which refuses
    rather than coming up unauthenticated. That is the safe direction for the one case this trades
    away, and it is why the window is a day rather than an hour.

    ``keep`` is never removed regardless of age: the caller's own file, passed so that a sweep run
    immediately after an install cannot delete what it just wrote."""
    directory = Path(root) if root is not None else fleet_cache_dir(API_KEY_DIR)
    spared = str(Path(keep).resolve()) if keep is not None else ""
    cutoff = (time.time() if now is None else float(now)) - max(0.0, float(older_than_s))
    removed: List[Path] = []
    try:
        candidates = sorted(directory.glob(f"{API_KEY_FILE_PREFIX}*{API_KEY_FILE_SUFFIX}"))
    except OSError as exc:  # pragma: no cover - unreadable cache directory
        LOG.debug("llamacpp: could not list %s (%s); not sweeping", directory, exc)
        return removed
    for candidate in candidates:
        try:
            if spared and str(candidate.resolve()) == spared:
                continue
            if candidate.stat().st_mtime > cutoff:
                continue
        except OSError:  # pragma: no cover - vanished between glob and stat
            continue
        if remove_api_key_file(candidate):
            removed.append(candidate)
    if removed:
        LOG.info("llamacpp: removed %d abandoned api key file(s) from %s", len(removed), directory)
    return removed


# =============================================================================================
# The adapter
# =============================================================================================
@register_adapter
class LlamaCppAdapter(RuntimeAdapter):
    """Drives ``llama-server``: detect, gate, build, launch, watch, stop.

    One adapter instance may supervise several servers — nothing about a launched process is stored
    on ``self`` except the memoized detection result, which is a property of the MACHINE and not of
    any server. That is what lets the CLI construct an adapter, launch three benchmark candidates
    in sequence, and stop each one with the same object (or with a fresh one)."""

    name = RUNTIME_NAME
    description = "llama.cpp server (GGUF; GPU, hybrid, CPU and mmap-from-disk)"

    def __init__(self, *, runner: Optional[Runner] = None, fetch: Optional[Fetcher] = None,
                 binary: Optional[str] = None) -> None:
        """``runner``/``fetch`` are the injection seams that keep the test suite hermetic: with both
        supplied, every method below runs without spawning a process or opening a socket.
        ``binary`` short-circuits discovery for a caller that already knows the path."""
        self._runner: Runner = runner or default_runner
        self._fetch: Fetcher = fetch or http_get
        self._binary_override = binary
        self._profile_cache: Optional[RuntimeProfile] = None
        self._caps_cache: Optional[HelpCapabilities] = None
        self._devices_cache: Optional[DeviceProbe] = None
        #: The most recent :class:`BuildResult` from :meth:`build_command`, so a caller that wants
        #: the dropped-flag list can reach it without re-running the (pure) builder.
        self.last_build: Optional[BuildResult] = None

    # -- discovery ----------------------------------------------------------------------------
    def detect(self, *, env: Optional[Mapping[str, str]] = None, refresh: bool = False) -> RuntimeProfile:
        """Find the binary, ask it for its version and its help, and report what it can do.

        Two subprocess calls, both through the injected runner, both non-fatal. The result is
        memoized (``refresh=True`` forces a re-probe) because ranking dozens of candidates asks
        about capabilities repeatedly and paying two process spawns per question would make
        planning slower than launching.

        Availability is defined as "we found a binary AND at least one probe produced output". A
        binary that exists but cannot run — the classic missing-CUDA-DLL case on Windows — is
        reported ``available=False`` with the loader's own error in ``notes``, which is the message
        the user needs. Reporting it available and failing at launch would waste a model load."""
        if self._profile_cache is not None and not refresh:
            return self._profile_cache
        # A refresh re-asks the machine, and the device list is a fact about the machine too — a
        # stale one would survive the very repair (dropping the CUDA runtime DLLs into place) that
        # a caller refreshes in order to observe.
        self._devices_cache = None

        binary = self._binary_override
        searched: List[str] = []
        if not binary:
            binary, searched = find_binary(env=env)
        if not binary:
            profile = RuntimeProfile(
                name=self.name, available=False,
                notes="llama-server not found. Set " + BINARY_ENV_VAR + " to its path, or install "
                      "llama.cpp. Looked in: " + ", ".join(searched[:12]) +
                      ("..." if len(searched) > 12 else ""),
            )
            self._profile_cache = profile
            self._caps_cache = HelpCapabilities(source="help")
            return profile

        version_res = self._runner([binary, "--version"], PROBE_TIMEOUT_S)
        help_res = self._runner([binary, "--help"], PROBE_TIMEOUT_S)
        caps = parse_help(help_res.text)
        version = parse_version(version_res.text) or parse_version(help_res.text)
        caps.version = version

        notes_parts: List[str] = []
        available = version_res.ok or help_res.ok
        if not available:
            reason = version_res.error or help_res.error or "produced no output"
            notes_parts.append(f"found {binary} but it could not be probed ({reason})")
        if available and not caps.known:
            notes_parts.append(
                "--help could not be parsed, so no optional flags will be used; the launch will "
                "fall back to llama.cpp's long-standing baseline flags"
            )
        if caps.known:
            notes_parts.append(f"{len(caps.flags)} flags detected from --help")

        profile = RuntimeProfile(
            name=self.name,
            version=version,
            available=available,
            backends=parse_backends(version_res.text),
            features=caps.features,
            binary=binary,
            notes="; ".join(notes_parts),
        )
        self._profile_cache = profile
        self._caps_cache = caps
        return profile

    def capabilities(self, *, refresh: bool = False) -> HelpCapabilities:
        """The parsed flag set for the detected binary, running :meth:`detect` if needed."""
        if self._caps_cache is None or refresh:
            self.detect(refresh=refresh)
        return self._caps_cache or HelpCapabilities(source="help")

    def probe_devices(self, *, env: Optional[Mapping[str, str]] = None,
                      refresh: bool = False) -> DeviceProbe:
        """Ask the binary to enumerate the devices its backend can see. One spawn, memoized.

        This is the only question in the adapter whose *negative* answer is trustworthy, and it is
        deliberately separate from :meth:`detect`. ``detect`` reads the ``--version`` banner, which
        says what the build was COMPILED with; this runs the enumeration path, which says what the
        build can actually REACH right now. The two disagree in exactly the case that matters: a
        Windows CUDA bundle unpacked without its ``cudart`` side-bundle still prints ``CUDA`` in its
        banner (the string is baked in at compile time) and enumerates zero devices, because
        ``ggml-cuda.dll`` cannot load without ``cudart64_*.dll`` beside it.

        Both the installer (:func:`forgeloop.fleet.install.verify_install`) and the launch path use
        this one implementation. A second copy in the installer was the obvious shortcut and it is
        the same mistake ``BINARY_NAMES`` and ``_status_of`` are shared to avoid: two parsers of the
        same output drift, and the drift shows up as "the installer says it has a GPU and the server
        runs on the CPU".

        Never raises. A binary that will not run, or a build too old for the flag, comes back as
        :data:`DEVICES_UNKNOWN` — which every caller must treat as "we could not tell"."""
        if self._devices_cache is not None and not refresh:
            return self._devices_cache
        binary = self._binary_override or (self._profile_cache.binary if self._profile_cache else None)
        if not binary:
            binary = self.detect(env=env).binary
        if not binary:
            probe = DeviceProbe(state=DEVICES_UNKNOWN, raw="")
            self._devices_cache = probe
            return probe
        result = self._runner([binary, DEVICE_LIST_FLAG], PROBE_TIMEOUT_S)
        # A runner-level failure (not found, not executable, timed out) is not a device answer. It
        # is carried into `raw` so a caller quoting the probe still shows the loader's own words.
        text = result.text if result.error is None else f"{result.text}\n{result.error}"
        probe = (DeviceProbe(state=DEVICES_UNKNOWN, raw=text) if result.error is not None
                 else parse_device_list(text))
        self._devices_cache = probe
        return probe

    # -- gating -------------------------------------------------------------------------------
    def supports(self, model: ModelProfile, config: InferenceConfig,
                 caps: Optional[HelpCapabilities] = None) -> Tuple[bool, str]:
        """Can this build run this model in this configuration? ``(ok, reason_or_caveat)``.

        Rejects a configuration whose *memory estimate would be wrong* if we launched it anyway.
        That is the dividing line between this method and :func:`build_argv`'s ``dropped`` list:
        a missing ``--alias`` costs nothing and is dropped; a missing ``--cache-type-k`` means the
        KV cache is 4x the size the planner budgeted for, so the candidate must be rejected and
        re-planned rather than launched into an OOM.

        Returns ``(True, caveat)`` — a truthy verdict WITH text — where we have a real reservation
        but no grounds to refuse, e.g. a context longer than the model's trained window."""
        caps = caps or self.capabilities()
        path = str(config.model_path or "")
        if path and not path.lower().endswith(".gguf"):
            return False, (f"llama.cpp serves GGUF files; {Path(path).name!r} is not one "
                           f"(convert it, or pick a GGUF build of this model)")

        if config.cache_type_k not in ("", "f16") or config.cache_type_v not in ("", "f16"):
            if not caps.has("--cache-type-k", "-ctk"):
                return False, ("this llama.cpp build cannot quantize the KV cache, and the plan "
                               "budgeted memory assuming it could")
        if config.flash_attn and not caps.has("--flash-attn", "-fa"):
            return False, ("this llama.cpp build has no flash attention, and the plan's memory "
                           "estimate assumed it")
        if config.tensor_split and not caps.has("--tensor-split", "-ts"):
            return False, "this llama.cpp build cannot split a model across multiple GPUs"
        if config.draft_model and not caps.has("--draft-model", "--model-draft", "-md"):
            return False, "this llama.cpp build does not support speculative decoding"

        profile = self._profile_cache
        if config.gpu_layers > 0 and profile is not None and profile.backends:
            if not any(b in profile.backends for b in GPU_BACKEND_TOKENS):
                # The version banner named no accelerator. That used to end the matter, and it is
                # not good enough: :func:`parse_backends` reads a BEST-EFFORT banner, and
                # llama.cpp b10588 prints only `version: 0.2.0-dev (build 10588, commit 70adb1b4c)`
                # / `built with Clang 20.1.8 for Windows x86_64` — no backend token at all, on a
                # CUDA build that drives an RTX 2060 perfectly well. `parse_backends` then returns
                # `["cpu"]`, which is truthy, and every candidate the planner sized for the GPU was
                # rejected here with "no GPU backend compiled in". The module docstring has always
                # said an empty backend list means "we could not tell"; this is the place that was
                # reading it as a denial.
                #
                # So ask the build itself. `--list-devices` is a measurement of what it can REACH
                # and it outranks the banner in both directions — one extra spawn, memoized, and
                # only on the path that was about to refuse.
                probe = self.probe_devices()
                if probe.accelerators:
                    return True, ("this build's version banner names no GPU backend, but it "
                                  f"enumerates {', '.join(str(d) for d in probe.accelerators)}; "
                                  f"the banner is best-effort and the device list is not, so "
                                  f"ForgeLoop is trusting the device list")
                if probe.definitive_none:
                    return False, ("this llama.cpp build enumerates no GPU devices, so "
                                   f"{config.gpu_layers} GPU layers cannot be honoured. If this is "
                                   f"a GPU build, its accelerator runtime is missing — on Windows "
                                   f"a CUDA build needs the `cudart-*` archive from the same "
                                   f"release unpacked beside it")
                return False, ("this llama.cpp build has no GPU backend compiled in, so "
                               f"{config.gpu_layers} GPU layers cannot be honoured")

        caveats: List[str] = []
        native = int(getattr(model, "context_native", 0) or 0)
        if native and int(config.context or 0) > native:
            caveats.append(
                f"context {config.context} exceeds this model's native {native}; llama.cpp will "
                f"extend it via RoPE scaling and quality past the trained window is unmeasured"
            )
        if not str(getattr(model, "architecture", "") or "").strip():
            caveats.append("model architecture unknown; the loader will decide at load time")
        return True, "; ".join(caveats)

    # -- command ------------------------------------------------------------------------------
    def build_command(self, config: InferenceConfig,
                      caps: Optional[HelpCapabilities] = None,
                      *, api_key_file: Optional[PathLike] = None) -> List[str]:
        """The argv, gated on detected capabilities. The dropped list is available afterwards as
        ``self.last_build`` (a :class:`BuildResult`) — the ABC signature returns a plain list so the
        planner stays runtime-agnostic, while callers that want to *surface* the drops (the CLI) can
        reach for the richer record or call :func:`build_argv` directly.

        ``api_key_file`` is passed straight through to :func:`build_argv`; it is here so a caller
        can *preview* the command a locked launch would run without launching it."""
        caps = caps or self.capabilities()
        binary = self._binary_override or (self._profile_cache.binary if self._profile_cache else None)
        result = build_argv(config, caps, binary=binary or BINARY_NAMES[0],
                            api_key_file=api_key_file)
        self.last_build = result
        return list(result.argv)

    # -- launching ----------------------------------------------------------------------------
    def launch(
        self,
        config: InferenceConfig,
        *,
        timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        caps: Optional[HelpCapabilities] = None,
        spawn: Optional[Callable[..., Any]] = None,
        sleep: Optional[Callable[[float], None]] = None,
        clock: Optional[Callable[[], float]] = None,
        poll_interval_s: float = READY_POLL_INTERVAL_S,
        log_dir: Optional[Path] = None,
        api_key_file: Optional[PathLike] = None,
    ) -> RuntimeHandle:
        """Start llama-server and return only once it answers. Raises :class:`LaunchError` otherwise.

        The sequence, and the reason for each step:

        1. **Resolve and validate before spawning.** A missing binary or a missing model file is
           caught here, as ``binary_missing`` / ``model_missing``, rather than as an opaque exit
           code thirty seconds later.
        2. **Pick a port** if the config did not fix one, preferring :data:`DEFAULT_PORT`.
        3. **Redirect the child to a log file**, never to a pipe. A pipe nobody drains fills its OS
           buffer and deadlocks a loader that prints a progress bar per tensor — a hang that looks
           exactly like a slow model.
        4. **New process group** (``CREATE_NEW_PROCESS_GROUP`` on Windows, ``start_new_session`` on
           POSIX) so :meth:`stop` can signal the whole tree, and so a Ctrl-C in ForgeLoop's console
           does not race us to the child.
        5. **Poll ``/health``**, falling back to ``/v1/models`` for builds that predate it, while
           watching ``Popen.poll()`` — because the common failure is that the process is already
           dead and polling an endpoint on a corpse for five minutes is the worst possible UX.
        6. **On any failure, read the log tail, classify it, and raise with both.**

        ``spawn``/``sleep``/``clock`` are injection seams for the tests; with them supplied this
        method runs to completion without creating a process.

        ``api_key_file`` locks the server itself: the path is emitted as ``--api-key-file`` (gated
        on this build's ``--help``, like every other flag) and llama-server then refuses any request
        that does not present a key from that file. **This method does not create the file and does
        not delete it** — see :func:`install_api_key_file` and :func:`remove_api_key_file`, and
        :meth:`forgeloop.fleet.session.Session.stop` for the pair being closed in a ``finally``.
        Ownership sits with the caller because the file must outlive this call (llama-server reads it
        at startup, and the recovery ladder may relaunch several times against the same file) and
        must not outlive the session. What this method does do is refuse to launch when the path is
        not there: a missing key file means the server would come up **unauthenticated**, and
        starting it anyway would hand the user a lock they believe is closed. That check is the one
        place the flag is not merely best-effort.

        The file's contents never reach the argv, the launch log, an exception message or a note.
        The path does, and is meant to."""
        spawn_fn = spawn or _default_spawn
        sleep_fn = sleep or time.sleep
        clock_fn = clock or time.monotonic

        caps = caps or self.capabilities()
        binary = self._binary_override or (self._profile_cache.binary if self._profile_cache else None)
        if not binary:
            profile = self.detect()
            binary = profile.binary
        if not binary:
            raise LaunchError(
                "no llama-server binary found; set " + BINARY_ENV_VAR + " to its path or install "
                "llama.cpp",
                kind=KIND_BINARY_MISSING,
            )

        model_path = Path(str(config.model_path))
        if not str(config.model_path).strip():
            raise LaunchError("no model path in the configuration", kind=KIND_MODEL_MISSING)
        if not model_path.exists():
            raise LaunchError(f"model file does not exist: {model_path}", kind=KIND_MODEL_MISSING)

        if api_key_file is not None and not Path(api_key_file).is_file():
            raise LaunchError(
                f"the api key file {api_key_file} does not exist. ForgeLoop was asked to lock "
                f"llama-server with it and will not start the server without it — the server would "
                f"come up with no authentication at all, which is the opposite of what was asked",
                kind=KIND_UNKNOWN,
            )

        port = int(config.port or 0)
        if port <= 0:
            port = pick_port(DEFAULT_PORT, str(config.host or DEFAULT_HOST))
            config = _with_port(config, port)

        built = build_argv(config, caps, binary=binary, api_key_file=api_key_file)
        host = str(config.host or DEFAULT_HOST)
        base_url = f"http://{host}:{port}"

        log_root = Path(log_dir) if log_dir is not None else fleet_cache_dir("logs")
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        log_path = Path(log_root) / f"llama-{port}-{stamp}-{config.key()}.log"
        started_at = now()

        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(log_path, "ab", buffering=0)
        except OSError as exc:
            raise LaunchError(f"could not open a launch log at {log_path}: {exc}",
                              kind=KIND_UNKNOWN, command=built.argv) from exc

        header = (
            f"# ForgeLoop fleet launch {stamp}\n"
            f"# {built.as_command()}\n"
        ).encode("utf-8", errors="replace")
        try:
            log_file.write(header)
            proc = spawn_fn(built.argv, log_file)
        except (OSError, ValueError) as exc:
            _close_quietly(log_file)
            raise LaunchError(f"could not start llama-server: {exc}", kind=KIND_CRASHED,
                              command=built.argv, log_tail=tail_lines(log_path, LOG_TAIL_LINES)) from exc
        finally:
            # The child inherited its own descriptor; ours is redundant and holding it open would
            # keep the file locked on Windows after the server exits.
            _close_quietly(log_file)

        handle = RuntimeHandle(
            pid=int(getattr(proc, "pid", 0) or 0),
            popen=proc,
            base_url=base_url,
            config=config,
            log_path=log_path,
            started_at=started_at,
            command=list(built.argv),
            dropped=list(built.dropped),
            notes=list(built.notes),
        )

        deadline = clock_fn() + max(0.0, float(timeout_s))
        while True:
            rc = _poll(proc)
            if rc is not None:
                tail = tail_lines(log_path, LOG_TAIL_LINES)
                kind = classify_failure("\n".join(tail))
                raise LaunchError(
                    f"llama-server exited during startup ({_kind_hint(kind)})",
                    kind=kind if kind != KIND_UNKNOWN else KIND_CRASHED,
                    log_tail=tail, command=built.argv, returncode=rc,
                )
            if self._probe_ready(base_url):
                handle.ready_at = now()
                return handle
            if clock_fn() >= deadline:
                tail = tail_lines(log_path, LOG_TAIL_LINES)
                kind = classify_failure("\n".join(tail))
                self.stop(handle)
                raise LaunchError(
                    f"llama-server did not become ready within {timeout_s:g}s "
                    f"(the process was still alive; a very large model on a cold cache can need "
                    f"longer, so retrying with a higher timeout may work)",
                    kind=kind if kind != KIND_UNKNOWN else KIND_TIMEOUT,
                    log_tail=tail, command=built.argv,
                )
            sleep_fn(max(0.0, float(poll_interval_s)))

    def _probe_ready(self, base_url: str) -> bool:
        """Is the server serving? ``/health`` first, ``/v1/models`` as the legacy fallback.

        llama.cpp's ``/health`` answers 503 with ``{"status": "loading model"}`` while loading and
        200 once ready, which is exactly the signal we want. Builds older than that endpoint return
        404, so a 404 (not an exception) triggers the fallback to ``/v1/models``, which any
        OpenAI-compatible build answers. A refused connection means "not up yet" and is silent."""
        root = base_url.rstrip("/")
        try:
            status, body = self._fetch(f"{root}/health", PROBE_HTTP_TIMEOUT_S)
        except OSError:
            return False
        except Exception:
            return False
        if status == 200 and "error" not in body.lower():
            return True
        if status in (404, 501):
            try:
                status2, _ = self._fetch(f"{root}/v1/models", PROBE_HTTP_TIMEOUT_S)
            except OSError:
                return False
            except Exception:
                return False
            return status2 == 200
        return False

    # -- lifecycle ----------------------------------------------------------------------------
    def stop(self, handle: RuntimeHandle, *, grace_s: float = DEFAULT_STOP_GRACE_S,
             signaller: Optional[Callable[[RuntimeHandle], None]] = None) -> None:
        """Terminate, wait, kill. Idempotent, never raises, safe on an already-dead process.

        Escalation, gentlest first, because llama-server flushes its KV cache and closes its log on
        a clean exit and we would rather have that than not:

        1. A group-wide polite signal — ``CTRL_BREAK_EVENT`` to the process group on Windows (which
           is why :meth:`launch` created one), ``SIGTERM`` to the process group on POSIX. Group-wide
           rather than process-wide so a runtime that spawned helpers goes with it.
        2. ``wait(grace_s)``.
        3. ``terminate()`` then ``kill()``, each followed by a short wait.

        Never raising is a hard requirement, not politeness: ``stop`` runs in ``finally`` blocks and
        during exception propagation, and an exception raised here would replace the real error the
        user needs to see with a secondary one about a process that was already gone."""
        proc = handle.popen
        if proc is None:
            return
        if _poll(proc) is not None:
            return

        try:
            (signaller or _default_signal)(handle)
        except Exception:
            pass
        if _wait(proc, grace_s) is not None:
            return

        for method in ("terminate", "kill"):
            fn = getattr(proc, method, None)
            if fn is None:
                continue
            try:
                fn()
            except Exception:
                continue
            if _wait(proc, min(5.0, max(1.0, grace_s / 2.0))) is not None:
                return

    def health(self, handle: RuntimeHandle) -> bool:
        """Is this server answering right now? Cheap, bool-only, never raises.

        Distinct from :attr:`RuntimeHandle.alive`: a process can be alive and not yet (or no longer)
        serving. Callers deciding whether to send a request want this one."""
        if not handle.base_url:
            return False
        return self._probe_ready(handle.base_url)

    def metrics(self, handle: RuntimeHandle) -> Dict[str, Any]:
        """Process facts plus whatever ``/metrics`` reports. Absent numbers are ABSENT.

        The server-side keys come from llama.cpp's Prometheus endpoint (enabled by the ``--metrics``
        flag :func:`build_argv` adds when the build supports it) with the ``llamacpp:`` prefix
        stripped: ``prompt_tokens_total``, ``tokens_predicted_total``, ``kv_cache_usage_ratio``,
        ``requests_processing``, and so on. If the endpoint is missing or disabled, the returned
        dict contains only the process facts — it never contains a zero standing in for an unknown,
        because a caller charting ``kv_cache_usage_ratio`` must be able to see the gap."""
        out: Dict[str, Any] = {
            "runtime": self.name,
            "pid": handle.pid,
            "base_url": handle.base_url,
            "alive": handle.alive,
        }
        if handle.started_at:
            out["uptime_s"] = max(0.0, now() - float(handle.started_at))
        load_s = handle.load_time_s
        if load_s is not None:
            out["load_time_s"] = load_s
        if not handle.base_url:
            return out
        try:
            status, body = self._fetch(f"{handle.base_url.rstrip('/')}/metrics", PROBE_HTTP_TIMEOUT_S)
        except Exception:
            return out
        if status != 200:
            return out
        out.update(parse_prometheus(body))
        return out


def parse_prometheus(text: str) -> Dict[str, float]:
    """Parse llama.cpp's Prometheus exposition into ``{name: value}``. PURE, lossy on purpose.

    Comments (``# HELP``/``# TYPE``) are skipped, the ``llamacpp:`` namespace prefix is stripped so
    callers read ``kv_cache_usage_ratio`` rather than ``llamacpp:kv_cache_usage_ratio``, and labels
    are ignored — llama.cpp emits none today, and a metric that grew labels would be dropped rather
    than silently collapsed into one number. Non-numeric values (``NaN``, ``+Inf``) are dropped for
    the same reason every formatter in :mod:`forgeloop.fleet.util` maps them to ``"?"``: a NaN that
    reaches a comparison is a decision made on nonsense."""
    out: Dict[str, float] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name, value = parts[0], parts[1]
        if "{" in name:
            continue
        try:
            num = float(value)
        except ValueError:
            continue
        if num != num or num in (float("inf"), float("-inf")):
            continue
        out[name.split(":", 1)[-1]] = num
    return out


# =============================================================================================
# Process helpers
# =============================================================================================
#: Environment variables the LAUNCHED SERVER needs on top of the fleet's shared allowlist.
#:
#: :data:`forgeloop.fleet.security.KEEP_ENV_VARS` is written for "a runtime process", and covers the
#: universals (PATH, SYSTEMROOT, TEMP, HOME, the CUDA/HIP device selectors, the thread-count knobs).
#: These are the llama.cpp-specific additions, each with the reason it is here — a scrubbed
#: environment that stops the server from starting is not a security control, it is an outage.
#:
#: ``CUDA_PATH`` / ``CUDA_HOME``: where the CUDA Toolkit installer puts the runtime DLLs on Windows.
#: A build that links them dynamically and is not next to them finds them through this.
#: ``PROGRAMDATA`` / ``PROGRAMFILES`` / ``LOCALAPPDATA`` / ``APPDATA``: WDDM drivers and the Vulkan
#: loader read their ICD manifests out of these directories; a Vulkan build with no APPDATA
#: enumerates no devices and silently falls back to CPU.
#: ``HSA_OVERRIDE_GFX_VERSION``: the standard ROCm escape hatch for an unsupported-but-working GPU.
#: ``COMPUTERNAME`` / ``USERNAME``: some CRT and logging paths expect them to exist on Windows.
LLAMA_SERVER_EXTRA_ENV: Tuple[str, ...] = (
    "CUDA_PATH", "CUDA_HOME", "CUDA_MODULE_LOADING",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA", "APPDATA",
    "HSA_OVERRIDE_GFX_VERSION", "VK_DRIVER_FILES", "VK_LAYER_PATH",
    "COMPUTERNAME", "USERNAME",
)


def server_env(base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The environment the launched llama-server actually receives.

    :func:`forgeloop.fleet.security.sandbox_env` with :data:`LLAMA_SERVER_EXTRA_ENV` admitted, and
    **never** the Hugging Face token: a running inference server makes no outbound requests and has
    no use for a credential, while a model that turned out to be hostile very much does.

    This function exists because for a while ``sandbox_env`` did not: the module was written,
    documented and tested, and then nothing on the launch path called it, so every server ForgeLoop
    started inherited the whole of the user's environment — AWS keys, GitHub tokens and all. A
    security control that is not wired in is worse than one that does not exist, because the
    documentation says it is there.

    It is still HYGIENE, NOT ISOLATION, exactly as ``security.sandbox_env`` says at length: the
    child runs as the user, with the user's filesystem and the user's network. It raises the cost
    of taking a secret from "read an environment variable" to "read a file". If that is not enough
    for the model you are about to run, do not run it."""
    from forgeloop.fleet.security import sandbox_env

    return sandbox_env(base_env, keep_hf_token=False, extra_keep=LLAMA_SERVER_EXTRA_ENV)


def _default_spawn(argv: Sequence[str], log_file: Any) -> "subprocess.Popen":
    """``Popen`` with both streams to ``log_file``, a scrubbed environment, and its own group.

    The process-group flags are what make :meth:`LlamaCppAdapter.stop` able to take down a tree,
    and on Windows they additionally detach the child from ForgeLoop's console so that a Ctrl-C
    aimed at the CLI does not kill the server out from under an orderly shutdown. ``close_fds`` is
    left at the default (True on both platforms in modern Python) so the child does not inherit
    ForgeLoop's other descriptors — and ``env`` is :func:`server_env` so it does not inherit the
    user's credentials either."""
    kwargs: Dict[str, Any] = {
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": server_env(),
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen([str(a) for a in argv], **kwargs)  # noqa: S603


def _default_signal(handle: RuntimeHandle) -> None:
    """Send the polite, GROUP-WIDE stop signal for this platform. Raises on failure (caller catches).

    Windows has no SIGTERM; ``CTRL_BREAK_EVENT`` sent to the group id (which equals the child's pid,
    because :func:`_default_spawn` created the group) is the closest equivalent and is the only
    console signal that can be directed at another group. It reaches only children attached to a
    console, which is why :meth:`LlamaCppAdapter.stop` always escalates to ``terminate``/``kill``
    rather than trusting it."""
    pid = int(handle.pid or getattr(handle.popen, "pid", 0) or 0)
    if pid <= 0:
        raise OSError("no pid to signal")
    if os.name == "nt":
        os.kill(pid, getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        return
    os.killpg(os.getpgid(pid), signal.SIGTERM)


def _poll(proc: Any) -> Optional[int]:
    """``proc.poll()``, mapping any failure to ``None`` ("still running / cannot tell")."""
    try:
        return proc.poll()
    except Exception:
        return None


def _wait(proc: Any, timeout_s: float) -> Optional[int]:
    """``proc.wait(timeout)``, returning ``None`` if it did not exit in time or could not be waited."""
    try:
        return proc.wait(timeout=timeout_s)
    except Exception:
        return None


def _close_quietly(fh: Any) -> None:
    try:
        fh.close()
    except Exception:
        pass


def _with_port(config: InferenceConfig, port: int) -> InferenceConfig:
    """A copy of ``config`` with a new port.

    A copy rather than a mutation because the caller's config is often a candidate the planner
    still holds and will compare against others; changing it underneath them would move a value
    that ``InferenceConfig.key()`` deliberately excludes but that the caller may still print."""
    data = config.to_dict()
    data["port"] = int(port)
    return InferenceConfig.from_dict(data)


def _kind_hint(kind: str) -> str:
    """A short human phrase for a failure kind, for the first line of a :class:`LaunchError`."""
    return {
        KIND_OOM: "out of memory",
        KIND_UNKNOWN_ARCH: "this build does not know the model architecture",
        KIND_UNSUPPORTED_QUANT: "this build cannot read the model's quantization",
        KIND_LOAD_FAILED: "the model failed to load",
        KIND_PORT_IN_USE: "the port was already in use",
        KIND_TIMEOUT: "timed out",
        KIND_CRASHED: "reason unclear - see the log below",
        KIND_UNKNOWN: "reason unclear - see the log below",
    }.get(kind, kind)


__all__ = [
    "API_KEY_DIR", "API_KEY_FILE_PREFIX", "API_KEY_FILE_SUFFIX", "API_KEY_FLAG",
    "STALE_API_KEY_FILE_S",
    "BINARY_ENV_VAR", "BINARY_NAMES", "DEFAULT_HOST", "DEFAULT_PORT", "DEFAULT_READY_TIMEOUT_S",
    "DEFAULT_STOP_GRACE_S", "DEVICES_LISTED", "DEVICES_NONE", "DEVICES_UNKNOWN",
    "DEVICE_LIST_FLAG", "GPU_BACKEND_TOKENS", "NON_ACCELERATOR_DEVICE_IDS",
    "PROBE_TIMEOUT_S", "READY_POLL_INTERVAL_S", "RESERVED_EXTRA_KEYS",
    "BATCH15_EXTRA_KEYS", "RETIRED_SPEC_FLAGS",
    "RUNTIME_NAME",
    "BuildResult", "CommandResult", "Device", "DeviceProbe", "HelpCapabilities", "LlamaCppAdapter",
    "api_key_file_path", "build_argv", "classify_failure", "default_runner", "find_binary",
    "http_get", "install_api_key_file", "parse_backends", "parse_device_list", "parse_help",
    "parse_prometheus", "parse_version", "pick_port", "port_is_free", "remove_api_key_file",
    "sweep_api_key_files",
]
