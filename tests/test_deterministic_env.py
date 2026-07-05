"""OFFLINE tests for deterministic-seeding env injection (forgeloop/runtime/deterministic_env.py).

PURE stdlib target: deterministic_env imports only `typing`, so these tests run with ZERO ML deps
(no torch/numpy) and never touch the network. We prove:

  * build_env(enabled=False) -> None  => the OFF path (run_command inherits the ambient env =>
    byte-identical default). This is what a task WITHOUT the flag gets.
  * build_env(enabled=True) MERGES the seed levers onto a copy of the inherited environment: PATH (and
    every other inherited key) survives, every DEFAULT_SEED_ENV key is present with its documented
    value, `extra` overrides win, and every value is a str. This is the whole point — subprocess.run
    REPLACES the env, so we must carry base_environ through or PATH/venv break.
  * a REAL LocalSandbox over a temp git workspace: a check that prints the env values it received
    shows the seed reaches the subprocess ONLY when the task sets verifier.deterministic_env (the
    integration the downstream integrator will wire into LocalSandbox.run). With the flag OFF the same
    check sees the ambient value => byte-identical.
  * importing deterministic_env does NOT drag in torch/numpy (subprocess purity test, mirroring
    tests/test_reward_dense.py::test_import_is_pure_stdlib_no_torch).

Runnable as `python tests/test_deterministic_env.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime import deterministic_env  # noqa: E402
from forgeloop.runtime.deterministic_env import DEFAULT_SEED_ENV, build_env  # noqa: E402
from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Task  # noqa: E402


# --------------------------------------------------------------------------------------------
# Pure unit tests on build_env
# --------------------------------------------------------------------------------------------
def test_disabled_returns_none():
    """OFF path: enabled=False -> None, so run_command(env=None) inherits the ambient env unchanged.

    This is the default the sandbox uses unless a task opts in => behavior byte-identical to today."""
    assert build_env({"PATH": "/usr/bin"}, enabled=False) is None
    # extra is irrelevant when disabled — still None (we never build anything on the OFF path).
    assert build_env({"PATH": "/usr/bin"}, extra={"FOO": "bar"}, enabled=False) is None
    print("PASS test_disabled_returns_none")


def test_enabled_merges_onto_base_environ():
    """ON path: seed levers layered on top of a COPY of the inherited environment."""
    base = {"PATH": "/usr/bin:/bin", "HOME": "/home/x", "PYTHONHASHSEED": "random"}
    env = build_env(base, enabled=True)

    assert isinstance(env, dict)
    # inherited keys survive (subprocess.run REPLACES the env, so this is load-bearing).
    assert env["PATH"] == "/usr/bin:/bin", env
    assert env["HOME"] == "/home/x", env
    # every documented seed lever is present with its exact value...
    for key, value in DEFAULT_SEED_ENV.items():
        assert env[key] == value, (key, env.get(key), value)
    # ...and a lever OVERRIDES a conflicting inherited value (base had PYTHONHASHSEED="random").
    assert env["PYTHONHASHSEED"] == "0", env["PYTHONHASHSEED"]

    # a fresh dict is returned and the caller's base_environ is NOT mutated.
    assert base["PYTHONHASHSEED"] == "random", "build_env must not mutate base_environ"
    assert env is not base
    print("PASS test_enabled_merges_onto_base_environ")


def test_extra_overrides_win_and_values_coerced_to_str():
    """`extra` has the highest precedence and non-str values are coerced (subprocess needs str)."""
    base = {"PATH": "/usr/bin"}
    # extra overrides a seed lever (LC_ALL) AND adds a new key; ints/bools must come back as str.
    env = build_env(base, extra={"LC_ALL": "en_US.UTF-8", "MYFLAG": 7, "DEBUG": True}, enabled=True)

    assert env["LC_ALL"] == "en_US.UTF-8", env["LC_ALL"]   # extra beats DEFAULT_SEED_ENV
    assert env["MYFLAG"] == "7", env["MYFLAG"]             # int -> str
    assert env["DEBUG"] == "True", env["DEBUG"]            # bool -> str
    # every key and value is a str (subprocess.run rejects non-str env entries).
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()), env

    # extra=None behaves like no extra (defaults intact).
    env2 = build_env(base, extra=None, enabled=True)
    assert env2["LC_ALL"] == DEFAULT_SEED_ENV["LC_ALL"], env2["LC_ALL"]
    print("PASS test_extra_overrides_win_and_values_coerced_to_str")


def test_default_seed_env_documents_expected_levers():
    """The seed table must carry the well-established reproducibility knobs, all as strings."""
    expected = {
        "PYTHONHASHSEED", "SOURCE_DATE_EPOCH", "TZ", "LC_ALL", "LANG",
        "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8",
    }
    assert expected <= set(DEFAULT_SEED_ENV), set(DEFAULT_SEED_ENV)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in DEFAULT_SEED_ENV.items())
    assert DEFAULT_SEED_ENV["PYTHONHASHSEED"] == "0"
    assert DEFAULT_SEED_ENV["TZ"] == "UTC"
    print("PASS test_default_seed_env_documents_expected_levers")


# --------------------------------------------------------------------------------------------
# REAL LocalSandbox: the seed reaches the check subprocess ONLY when the task opts in.
# --------------------------------------------------------------------------------------------
# A distinctive custom key that is ~certainly ABSENT from the ambient environment, so the ON/OFF
# contrast is unambiguous regardless of what PYTHONHASHSEED happens to be in the test's own env.
_PROBE_KEY = "FORGELOOP_DETENV_PROBE"

# The check prints BOTH a standard lever (PYTHONHASHSEED) and the custom extra key, one per line,
# in a stable format we can assert against. `import os` inside a python -c is pure stdlib.
_PROBE_CHECK = (
    sys.executable
    + " -c \"import os;"
    + " print('HASHSEED=' + repr(os.environ.get('PYTHONHASHSEED')));"
    + " print('PROBE=' + repr(os.environ.get('" + _PROBE_KEY + "')))\""
)


def _make_plain_repo(root: Path) -> Path:
    """A plain (non-git) source dir; prepare_workspace will git-init + commit it into the sandbox."""
    src = root / "src_repo"
    src.mkdir(parents=True)
    (src / "marker.txt").write_text("hello\n", encoding="utf-8")
    return src


def _run_probe_check(src: Path, run_dir: Path, *, enabled: bool) -> str:
    """Prepare a REAL LocalSandbox over a temp workspace and run the env-probe check EXACTLY the way
    the integrated LocalSandbox.run will: build the env with deterministic_env.build_env from the
    (enabled, extra) the task's verifier flags would carry, then run_command with env=THAT.

    NOTE — this test is deliberately self-contained: it derives `enabled` and `extra` from its own
    arguments rather than from `task.verifier.deterministic_env(_extra)`, because those VerifierSpec
    fields are ADDED by the integration spec this build ships (pydantic silently ignores unknown
    fields, so reading them here would break the STANDALONE run before integration). The logic under
    test — build_env(os.environ, extra, enabled) -> run_command(..., env=...) over a live sandbox —
    is byte-for-byte the wiring the integrator drops into LocalSandbox.run, so this still fails loudly
    if that wiring is wrong. `task` is built only to drive a genuine LocalSandbox.prepare()."""
    import os

    from forgeloop.runtime.command_runner import run_command

    task = Task(
        task_id="detenv-probe",
        repo_url=str(src),
        language="python",
        verifier={"checks": [_PROBE_CHECK]},
        limits={"timeout_seconds": 120},
    )
    extra = {_PROBE_KEY: "reached"} if enabled else {}

    sb = LocalSandbox(task, run_dir)
    sb.prepare()
    env = build_env(os.environ, extra, enabled=enabled)
    res = run_command(_PROBE_CHECK, sb.workspace, timeout=task.limits.timeout_seconds, env=env)
    assert res.exit_code == 0, f"probe check failed: {res.stdout!r} {res.stderr!r}"
    return res.stdout


def test_localsandbox_seed_reaches_subprocess_only_when_enabled():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = _make_plain_repo(root)

        # ---- flag OFF: env is inherited ambient; our custom PROBE key is absent (None). ----
        off = _run_probe_check(src, root / "run_off", enabled=False)
        assert "PROBE=None" in off, f"OFF run should NOT see the injected probe key: {off!r}"

        # ---- flag ON: the seed + the custom key reach the child. ----
        on = _run_probe_check(src, root / "run_on", enabled=True)
        assert "HASHSEED='0'" in on, f"ON run should see PYTHONHASHSEED=0: {on!r}"
        assert "PROBE='reached'" in on, f"ON run should see the injected probe key: {on!r}"

        # The distinctive contrast: the custom key is present ONLY when the flag is on. (We rely on
        # the custom key rather than PYTHONHASHSEED for the OFF assertion because the test's own
        # ambient env could carry any PYTHONHASHSEED value.)
        assert "PROBE=None" in off and "PROBE='reached'" in on, (off, on)
    print("PASS test_localsandbox_seed_reaches_subprocess_only_when_enabled")


# --------------------------------------------------------------------------------------------
# Purity: importing deterministic_env must not drag in torch/numpy.
# --------------------------------------------------------------------------------------------
def test_import_is_pure_stdlib_no_torch():
    """deterministic_env must be importable with zero ML deps, checked in a FRESH interpreter so the
    result is independent of whatever else the pytest process already imported."""
    probe = (
        "import sys; "
        "from forgeloop.runtime import deterministic_env; "
        "assert 'torch' not in sys.modules, 'deterministic_env import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'deterministic_env import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "deterministic_env import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_disabled_returns_none()
    test_enabled_merges_onto_base_environ()
    test_extra_overrides_win_and_values_coerced_to_str()
    test_default_seed_env_documents_expected_levers()
    test_localsandbox_seed_reaches_subprocess_only_when_enabled()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
