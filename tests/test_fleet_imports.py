"""Batch-12: the import contract of ``forgeloop/fleet`` — cheap, silent, and stdlib-only.

Every other fleet suite imports the module it tests, which means none of them can see what the
import ITSELF did. This one can, because it runs in a subprocess where the dangerous primitives have
been replaced with landmines before the first fleet module is loaded.

Three promises are made in prose all over this package — ``forgeloop/fleet/__init__.py`` ("Importing
it is cheap and side-effect free — no detection runs, no process spawns, no network"),
``types.py`` ("Nothing here does I/O, spawns a process, touches a GPU, or imports anything outside
the standard library"), and the ``PURE STDLIB`` marker on individual modules. Prose does not fail a
build. These tests do:

1. **No side effects at import.** Not a subprocess, not a socket, not a directory created. This is
   what makes ``forgeloop --help`` and ``forgeloop status`` fast and what makes the package safe to
   import inside a sandbox that has no network namespace. A module-level ``detect()`` or a
   ``cache_root().mkdir()`` would be invisible until a user on a locked-down box filed a bug.
2. **No third-party imports.** The fleet's job is to run on a machine BEFORE anything is installed —
   no torch, no pynvml, no huggingface_hub, no numpy. A module-scope ``import numpy`` would make the
   hardware profiler crash on exactly the machines it exists to profile.
3. **No GPU and no llama.cpp binary required.** Implied by (1) and (2), and asserted directly by
   importing the runtime adapters, which must load and report "not available" rather than raise.

The audit runs in a subprocess for a reason: ``sys.modules`` is already full of fleet modules by the
time any test runs, so sabotage in-process would measure nothing. Failures name the module and the
primitive it touched.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FLEET_DIR = REPO_ROOT / "forgeloop" / "fleet"


def _fleet_modules() -> list[str]:
    """Every importable module in the package, discovered rather than listed.

    Discovery, not a hard-coded list: a ninth module added next month must be covered by these
    guarantees on the day it lands, not on the day someone remembers to update this file."""
    names = ["forgeloop.fleet"]
    for path in sorted(FLEET_DIR.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        names.append(".".join(parts))
    return sorted(set(names))


def _run_audit(body: str) -> subprocess.CompletedProcess:
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        # Import the heavy stdlib the sabotage below would otherwise break mid-initialisation
        # (ssl subclasses socket; asyncio touches getaddrinfo at import). These are stdlib and are
        # not what is under test — the test is about what FLEET modules do.
        "import os, socket, subprocess, pathlib, ssl, http.client, urllib.request\n"
        "import asyncio, asyncio.base_events, ctypes, ctypes.util\n"
        f"{body}\n"
        "import importlib\n"
        "bad = []\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except BaseException as exc:\n"
        "        bad.append('%s -> %s: %s' % (name, type(exc).__name__, exc))\n"
        "print('\\n'.join(bad))\n"
        "sys.exit(1 if bad else 0)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, *_fleet_modules()],
        capture_output=True, text=True, timeout=180, cwd=str(REPO_ROOT),
    )


def test_the_module_list_is_not_empty():
    """A discovery bug that found nothing would make every test below vacuously pass."""
    names = _fleet_modules()
    assert len(names) > 15, names
    assert "forgeloop.fleet.hardware" in names
    assert "forgeloop.fleet.runtimes.llamacpp" in names


def test_no_module_does_io_at_import_time():
    """No subprocess, no socket, no network, no directory creation while a fleet module loads.

    ``hardware.py`` shells out to ``nvidia-smi``/``wmic``, ``download.py`` opens sockets and
    ``cache.py`` creates directories — all of which is correct when CALLED and a bug when it happens
    because somebody typed ``import``. The landmines below make the difference observable."""
    sabotage = (
        "def _boom(what):\n"
        "    def f(*a, **k):\n"
        "        raise AssertionError('import-time %s: %r' % (what, a[:2]))\n"
        "    return f\n"
        "socket.socket.connect = _boom('socket.connect')\n"
        "socket.create_connection = _boom('socket.create_connection')\n"
        "socket.getaddrinfo = _boom('socket.getaddrinfo')\n"
        "urllib.request.urlopen = _boom('urlopen')\n"
        "urllib.request.build_opener = _boom('build_opener')\n"
        "subprocess.Popen = _boom('subprocess.Popen')\n"
        "subprocess.run = _boom('subprocess.run')\n"
        "subprocess.call = _boom('subprocess.call')\n"
        "subprocess.check_output = _boom('subprocess.check_output')\n"
        "os.system = _boom('os.system')\n"
        "os.popen = _boom('os.popen')\n"
        "os.mkdir = _boom('os.mkdir')\n"
        "os.makedirs = _boom('os.makedirs')\n"
        "os.replace = _boom('os.replace')\n"
        "pathlib.Path.mkdir = _boom('Path.mkdir')\n"
        "pathlib.Path.write_text = _boom('Path.write_text')\n"
        "pathlib.Path.write_bytes = _boom('Path.write_bytes')\n"
        "pathlib.Path.touch = _boom('Path.touch')\n"
    )
    result = _run_audit(sabotage)
    assert result.returncode == 0, f"import-time side effects:\n{result.stdout}{result.stderr}"


def test_no_module_imports_a_third_party_package():
    """The fleet must load on a machine where nothing is installed yet.

    That is not a stylistic preference: the hardware profiler and the planner run BEFORE ForgeLoop
    has asked the user to install anything, and on the machines least likely to have torch or
    pynvml. ``bandwidth.py`` may USE numpy when it is present — that import is inside a function and
    has a working fallback, which is the pattern this test permits and a module-scope import is not.
    """
    sabotage = (
        "BLOCKED = {'torch','pynvml','nvidia_ml_py','numpy','requests','httpx','huggingface_hub',\n"
        "           'transformers','psutil','yaml','pydantic','anthropic','openai','GPUtil',\n"
        "           'cpuinfo','wmi','py3nvml','llama_cpp','tqdm','safetensors','gguf','rich'}\n"
        "class _Blocker:\n"
        "    def find_module(self, name, path=None):\n"
        "        return self if name.split('.')[0] in BLOCKED else None\n"
        "    def load_module(self, name):\n"
        "        raise ImportError('blocked third-party import: %s' % name)\n"
        "sys.meta_path.insert(0, _Blocker())\n"
    )
    result = _run_audit(sabotage)
    assert result.returncode == 0, f"third-party imports at module scope:\n{result.stdout}{result.stderr}"


def test_the_runtime_adapters_load_without_a_binary_and_report_it(monkeypatch, tmp_path):
    """No llama.cpp on this machine is a normal state, not an exception.

    ``detect`` must return a profile saying ``available=False`` with a note telling the user how to
    fix it — the shape ``forgeloop doctor`` and ``fleet scan`` print. A raise here would take down
    both."""
    from forgeloop.fleet.runtimes import base as rb

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("FORGELOOP_LLAMA_SERVER", raising=False)
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))

    profiles = rb.detect_all()
    assert profiles, "at least one adapter must be registered"
    for profile in profiles:
        assert profile.available is False
        assert profile.notes, "an unavailable runtime must say how to make it available"


@pytest.mark.parametrize("name", ["forgeloop.fleet", "forgeloop.fleet.types", "forgeloop.fleet.util"])
def test_the_contract_modules_import_with_nothing_else_loaded(name):
    """``types`` and ``util`` are the bottom of the graph and must import entirely alone.

    Anything that imports ``forgeloop.fleet.types`` — including a caller outside the fleet — must
    not thereby drag in the hardware profiler or the runtime adapters."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        f"import {name}\n"
        "loaded = [m for m in sys.modules if m.startswith('forgeloop.fleet')]\n"
        "print(' '.join(sorted(loaded)))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            timeout=120, cwd=str(REPO_ROOT))
    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.split())
    forbidden = {"forgeloop.fleet.hardware", "forgeloop.fleet.runtimes",
                 "forgeloop.fleet.runtimes.llamacpp", "forgeloop.fleet.download",
                 "forgeloop.fleet.bench", "forgeloop.fleet.session"}
    assert not (loaded & forbidden), f"{name} pulled in {sorted(loaded & forbidden)}"


def test_forgeloop_cli_does_not_import_the_fleet_until_it_is_used():
    """``forgeloop --help`` and every non-fleet subcommand must not pay for the fleet.

    ``forgeloop/cli.py`` states this in ``_cmd_fleet``'s docstring — the import is deliberately
    inside the function because the fleet pulls in the hardware detector, the planner and the
    runtime adapters. A stray module-scope ``from forgeloop.fleet import ...`` added later would
    slow down every single ForgeLoop command and nothing else would notice."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import forgeloop.cli\n"
        "print(' '.join(sorted(m for m in sys.modules if m.startswith('forgeloop.fleet'))))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            timeout=120, cwd=str(REPO_ROOT))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"forgeloop.cli eagerly imported {result.stdout.strip()}"
