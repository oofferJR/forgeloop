"""Deterministic-seeding env injection — remove verifier nondeterminism AT THE SOURCE.

**reward = reality.** A verifier that flakes corrupts the reward signal: the *same* patch can score
PASS on one run and FAIL on the next, and every gradient computed from that verdict is partly noise.
Batch-4's :mod:`forgeloop.verifiers.determinism` DETECTS a flaky check by re-executing it and watching
for a verdict that isn't constant. This module is its PREVENTIVE companion: it removes the most common
*causes* of that flakiness before the check ever runs, by threading a small set of well-established
reproducibility environment variables into the real check subprocess.

ZERO models, pure stdlib. Nothing here scores, gates, or decides correctness — it only makes the real
toolchain's execution more deterministic. Importing this module must never drag in torch/numpy or touch
the network (there is a subprocess purity test asserting exactly that, mirroring
``tests/test_reward_dense.py::test_import_is_pure_stdlib_no_torch``).

CRITICAL env-merge contract. ``forgeloop.runtime.command_runner.run_command(env=...)`` passes ``env``
straight to ``subprocess.run(env=...)``, which **REPLACES** the whole environment (it does NOT merge).
So any env we hand it MUST already contain the inherited environment (PATH, PYTHON*, the venv, …) or the
child process breaks. :func:`build_env` therefore returns ``{**base_environ, **DEFAULT_SEED_ENV, **extra}``
— the seed levers layered *on top of* a copy of the inherited environment. When injection is disabled it
returns ``None`` so ``run_command`` inherits the ambient environment unchanged => byte-identical default.

Everything here is ADDITIVE and OFF BY DEFAULT: the sandbox only calls :func:`build_env` with
``enabled=True`` when a task explicitly opts in via ``verifier.deterministic_env``. With the flag off,
``build_env`` returns ``None`` and default behavior is byte-for-byte what it was before.
"""
from __future__ import annotations

from typing import Optional

# A fixed, timezone-free epoch: 2024-01-01T00:00:00Z. Used for SOURCE_DATE_EPOCH so any tool that
# stamps a build/artifact with "now" instead stamps this constant. 1704067200 == that instant.
_FIXED_EPOCH = "1704067200"

# Well-established reproducibility levers. Each entry documents WHY it removes a real, common source of
# verifier nondeterminism. These are deliberately conservative, widely-recognised knobs — not exotic
# per-tool flags — so injecting them is safe across arbitrary Python/Rust/shell check commands.
DEFAULT_SEED_ENV: dict[str, str] = {
    # Randomised hash seed is THE classic Python flake: set/dict/frozenset iteration order, and the
    # repr of anything derived from it, varies run-to-run when PYTHONHASHSEED is unset. Pinning it to
    # 0 makes hash-dependent ordering a deterministic function of the code under test.
    "PYTHONHASHSEED": "0",
    # Reproducible-builds standard: tools that embed "now" (doc timestamps, gzip mtimes, __DATE__,
    # generated manifests) read SOURCE_DATE_EPOCH when set and stamp THIS fixed instant instead of
    # wall-clock time — so a timestamp baked into an artifact can't flip a byte-diff / hash check.
    "SOURCE_DATE_EPOCH": _FIXED_EPOCH,
    # Timezone drives strftime/localtime output and any date formatting a test prints or compares.
    # Pinning TZ=UTC makes the check independent of the host's local timezone and DST state.
    "TZ": "UTC",
    # Locale governs collation (sort order), number/decimal formatting, and case-folding. LC_ALL=C
    # forces the deterministic byte-wise "C" locale so `sort`, string comparisons, and formatted
    # numbers don't depend on the host's configured locale.
    "LC_ALL": "C",
    # LANG is the lower-priority locale fallback; pin it to C as well so nothing slips through when a
    # tool consults LANG rather than LC_ALL.
    "LANG": "C",
    # Byte-compilation writes .pyc files whose presence/mtime and __pycache__ contents are a source of
    # incidental, order-sensitive filesystem churn during a check. Disabling it keeps the tree the
    # check produces identical run-to-run.
    "PYTHONDONTWRITEBYTECODE": "1",
    # Force UTF-8 for stdio and the default text encoding regardless of the host's code page (notably
    # on Windows, where the default is often cp1252). Removes "works on my machine" encoding-dependent
    # decode errors and differing repr/println bytes from the verdict.
    "PYTHONUTF8": "1",
}


def build_env(
    base_environ,
    extra: Optional[dict] = None,
    enabled: bool = True,
) -> Optional[dict]:
    """Build the environment mapping to hand to ``run_command(..., env=...)``.

    When ``enabled`` is True, return a NEW ``dict`` equal to
    ``{**base_environ, **DEFAULT_SEED_ENV, **(extra or {})}`` — the reproducibility levers (and any
    per-task ``extra`` overrides) layered on top of a *copy* of the inherited environment. We include
    ``base_environ`` because ``subprocess.run(env=...)`` REPLACES the environment; omitting it would
    strip PATH / the active venv / PYTHON* and break the child process. Precedence, low -> high:
    inherited env, then :data:`DEFAULT_SEED_ENV`, then ``extra`` — so a task can override any lever
    (or add its own, e.g. a fixed ``PYTHONPATH``) and its value wins. Every key AND value is coerced to
    ``str`` (``subprocess`` requires string env entries; a task's ``extra`` may carry ints/bools).

    When ``enabled`` is False, return ``None``. ``run_command`` then passes ``env=None`` to
    ``subprocess.run``, which inherits the ambient environment exactly as before => byte-identical
    default behavior. This is the OFF path and it is the default the sandbox uses unless a task opts in.

    Pure and deterministic: it reads no globals beyond the constant table, performs no I/O, does not
    mutate ``base_environ`` or ``extra``, and returns a fresh dict each call.
    """
    if not enabled:
        return None

    merged: dict[str, str] = {}
    # Copy the inherited environment first (lowest precedence) so PATH/venv/PYTHON* survive the
    # subprocess.run env REPLACEMENT. base_environ is typically os.environ (or os.environ.copy()); we
    # never mutate it — we only read its items into a fresh dict.
    for key, value in dict(base_environ).items():
        merged[str(key)] = str(value)
    # Layer the reproducibility levers on top.
    for key, value in DEFAULT_SEED_ENV.items():
        merged[str(key)] = str(value)
    # Per-task overrides win last.
    if extra:
        for key, value in dict(extra).items():
            merged[str(key)] = str(value)
    return merged
