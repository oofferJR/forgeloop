"""OFFLINE tests for the content-addressed verify cache (forgeloop.verifiers.verify_cache).

**reward = reality; the cache only ever replays a PRIOR REAL verdict.** The headline property is KEY
COMPLETENESS: ``verdict_key`` must change when ANY input that determines the real verdict changes —
a check command, a hidden check, a single file byte, base_commit, seal_history, the deterministic_env
flag/extra, language, protected-restore, or a post-verdict gate — and must be STABLE (identical) for
identical inputs, even across a fresh subprocess. If the key missed an input, a cache HIT would replay
a stale verdict for an execution that is not actually identical (a correctness bug), so we pin every
component down.

We also prove: a hit returns the EXACT stored verdict and increments ``hits``; ``cache=None`` ALWAYS
calls ``run_real`` (no memoization, byte-identical to not having the cache); a REAL LocalSandbox
round-trip over examples/passing_repo where a second identical verify is served from cache with the
SAME ``(passed, per_check)`` the real run produced; on-disk persistence round-trips; and the module is
pure stdlib (a subprocess asserts torch/numpy never land in sys.modules), mirroring
tests/test_reward_dense.py.

Runnable as ``python tests/test_verify_cache.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers import verify_cache  # noqa: E402
from forgeloop.verifiers.verify_cache import (  # noqa: E402
    VerifyCache,
    cached_verify,
    normalize_verdict,
    verdict_key,
)

_PASSING_REPO = (ROOT / "examples" / "passing_repo").as_posix()


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------
def _base_task() -> Task:
    """A representative Task exercising every verdict-determining verifier field."""
    return Task(
        task_id="verify-cache-fixture",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(
            setup=["python -c \"pass\""],
            checks=["python test_parser.py"],
            hidden_checks=[],
            seal_history=False,
        ),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _files() -> dict:
    return {"parser.py": "def parse(t):\n    return int(t.split(',')[0]) if t else None\n"}


# --------------------------------------------------------------------------------------------
# 1. KEY COMPLETENESS — the headline. Every verdict-determining input flips the key.
# --------------------------------------------------------------------------------------------
def test_key_is_stable_for_identical_inputs():
    """Same task + same files => byte-identical key, and independent of dict insertion order."""
    task = _base_task()
    files_a = {"a.py": "x = 1\n", "b.py": "y = 2\n"}
    files_b = {"b.py": "y = 2\n", "a.py": "x = 1\n"}  # same content, reversed insertion order
    k1 = verdict_key(task, files_a)
    k2 = verdict_key(task, files_b)
    assert k1 == k2, "key must be independent of file-map insertion order"
    assert len(k1) == 64 and all(c in "0123456789abcdef" for c in k1), f"expected sha256 hex: {k1}"
    # recomputing on a freshly-built identical task is identical too (no object-identity leakage)
    assert verdict_key(_base_task(), files_a) == k1
    print("PASS test_key_is_stable_for_identical_inputs")


def test_key_changes_on_single_file_byte():
    """One byte different in one file => different key (the code under test is a key input)."""
    task = _base_task()
    base = verdict_key(task, {"parser.py": "return 1\n"})
    changed = verdict_key(task, {"parser.py": "return 2\n"})
    assert base != changed, "a one-byte file change must change the key"
    # adding a whole new file also changes the key
    plus = verdict_key(task, {"parser.py": "return 1\n", "extra.py": "\n"})
    assert plus != base, "adding a file must change the key"
    print("PASS test_key_changes_on_single_file_byte")


def test_key_changes_on_each_verifier_field():
    """Flipping ANY verdict-determining verifier field changes the key; a no-op edit does not."""
    files = _files()
    base_task = _base_task()
    base = verdict_key(base_task, files)

    def _with(**verifier_overrides) -> str:
        t = _base_task()
        vd = t.verifier.model_dump()
        vd.update(verifier_overrides)
        t.verifier = VerifierSpec(**vd)
        return verdict_key(t, files)

    # a check command
    assert _with(checks=["python test_parser.py", "python -c \"assert True\""]) != base, "check add"
    assert _with(checks=["python OTHER.py"]) != base, "check change"
    # a hidden check
    assert _with(hidden_checks=["python -m pytest -q"]) != base, "hidden check add"
    # a setup command
    assert _with(setup=["python -c \"pass\"", "python -c \"pass\""]) != base, "setup add"
    # seal_history flag
    assert _with(seal_history=True) != base, "seal_history flip"
    # protected-restore flag + paths
    assert _with(restore_protected=True) != base, "restore_protected flip"
    assert _with(protected_paths=["test_parser.py"]) != base, "protected_paths change"
    # post-verdict gates that score_completion layers on
    assert _with(test_integrity=True) != base, "test_integrity flip"
    assert _with(coverage_gate=True) != base, "coverage_gate flip"
    assert _with(coverage_cmd="python -m pytest") != base, "coverage_cmd change"

    # A no-op: rebuilding the SAME verifier must NOT change the key.
    assert _with() == base, "rebuilding an identical verifier must keep the key stable"
    print("PASS test_key_changes_on_each_verifier_field")


def test_key_changes_on_base_commit_and_language():
    """base_commit and language are execution inputs: changing either changes the key."""
    files = _files()
    base = verdict_key(_base_task(), files)

    t_commit = _base_task()
    t_commit.base_commit = "deadbeef"
    assert verdict_key(t_commit, files) != base, "base_commit change must change the key"

    t_lang = _base_task()
    t_lang.language = "rust"
    assert verdict_key(t_lang, files) != base, "language change must change the key"
    print("PASS test_key_changes_on_base_commit_and_language")


def test_key_changes_on_timeout_seconds():
    """REGRESSION (Batch-7): limits.timeout_seconds is verdict-determining and MUST be in the key.

    run_verifier passes limits.timeout_seconds to sandbox.run for every setup+check, so a slow-but-
    correct check that finishes under a large timeout is killed (a 'timed out' FAIL) under a small
    one — timeout flips the verdict. Two tasks identical EXCEPT timeout_seconds must therefore key
    differently, or a disk-persisted (content-only) cache could serve one task the other's stale
    verdict. Pre-fix the key omitted timeout and these two collided.
    """
    files = _files()

    t1 = _base_task()
    t1.limits = Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0)
    t2 = _base_task()
    t2.limits = Limits(max_attempts=1, timeout_seconds=5, max_cost_usd=0.0)

    assert verdict_key(t1, files) != verdict_key(t2, files), (
        "tasks differing ONLY in limits.timeout_seconds must NOT share a cache key")

    # And it is STABLE: rebuilding the same timeout yields the same key (only timeout drives the diff).
    t1b = _base_task()
    t1b.limits = Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0)
    assert verdict_key(t1b, files) == verdict_key(t1, files), (
        "same timeout_seconds must keep the key stable")
    # A different max_attempts / max_cost_usd (NOT verdict-determining) must NOT change the key.
    t1c = _base_task()
    t1c.limits = Limits(max_attempts=9, timeout_seconds=120, max_cost_usd=7.5)
    assert verdict_key(t1c, files) == verdict_key(t1, files), (
        "only timeout_seconds is keyed; max_attempts / max_cost_usd must not perturb the key")
    print("PASS test_key_changes_on_timeout_seconds")


def test_key_changes_on_deterministic_env():
    """Upgrade-1's deterministic_env (flag + extra) must be in the key.

    The field does not exist on VerifierSpec yet, so we simulate Upgrade-1 with a tiny stand-in
    verifier carrying the future attributes. verdict_key reads them via getattr, so this proves the
    key is already complete for Upgrade-1 the day it lands: flipping the flag, and changing an extra
    env var, both change the key; an identical env leaves it stable.
    """
    files = _files()

    class _V:
        """Minimal verifier stand-in exposing exactly what verdict_key reads via getattr.

        Its non-det fields MIRROR _base_task().verifier exactly, so the ONLY difference between the
        explicit-off stand-in and a real Task is the deterministic_env attributes — letting the final
        assertion prove a real Task (no such attributes) keys identically to the explicit-off marker.
        """
        def __init__(self, det=False, extra=None):
            self.setup = ["python -c \"pass\""]
            self.checks = ["python test_parser.py"]
            self.hidden_checks = []
            self.seal_history = False
            self.restore_protected = False
            self.protected_paths = []
            self.test_integrity = False
            self.coverage_gate = False
            self.coverage_cmd = None
            self.deterministic_env = det
            self.deterministic_env_extra = extra or {}

    class _Limits:
        # Mirror _base_task().limits.timeout_seconds exactly: timeout_seconds is part of the key
        # (it can flip a slow check to a 'timed out' FAIL), so the stand-in must match the real Task
        # on it or the ONLY-det-env-differs invariant below would not hold.
        timeout_seconds = 120

    class _T:
        def __init__(self, verifier):
            self.language = "python"
            self.base_commit = "HEAD"
            self.verifier = verifier
            self.limits = _Limits()

    off = verdict_key(_T(_V(det=False)), files)
    on = verdict_key(_T(_V(det=True)), files)
    on_extra = verdict_key(_T(_V(det=True, extra={"PYTHONHASHSEED": "0"})), files)
    on_extra2 = verdict_key(_T(_V(det=True, extra={"PYTHONHASHSEED": "1"})), files)

    assert off != on, "flipping deterministic_env must change the key"
    assert on != on_extra, "adding a deterministic_env_extra var must change the key"
    assert on_extra != on_extra2, "changing a deterministic_env_extra VALUE must change the key"
    # stable + order-independent for identical extras
    assert verdict_key(_T(_V(det=True, extra={"A": "1", "B": "2"})), files) == \
           verdict_key(_T(_V(det=True, extra={"B": "2", "A": "1"})), files), "extra order-independent"
    # A real Task (no such attributes) must fall through to the stable "off" marker == off.
    assert verdict_key(_base_task(), files) == off, (
        "a Task without deterministic_env must key identically to the explicit-off stand-in")
    print("PASS test_key_changes_on_deterministic_env")


def test_key_is_stable_across_a_fresh_subprocess():
    """The key must be process-independent: no PYTHONHASHSEED / set-order leakage.

    We compute the key here, then compute it again in a FRESH interpreter (a new hash seed) and
    assert byte-equality. A set- or dict-order-dependent serialization would diverge across seeds.
    """
    files = _files()
    here = verdict_key(_base_task(), files)

    probe = (
        "import sys; from pathlib import Path; sys.path.insert(0, r'%s'); "
        "from forgeloop.schemas.task import Limits, Task, VerifierSpec; "
        "from forgeloop.verifiers.verify_cache import verdict_key; "
        "t = Task(task_id='verify-cache-fixture', repo_url=r'%s', base_commit='HEAD', "
        "language='python', allowed_paths=['parser.py'], forbidden_paths=['test_parser.py'], "
        "verifier=VerifierSpec(setup=['python -c \\\"pass\\\"'], checks=['python test_parser.py']), "
        "limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0), sandbox='local'); "
        "print(verdict_key(t, {'parser.py': \"def parse(t):\\n    return int(t.split(',')[0]) if t else None\\n\"}))"
    ) % (str(ROOT), _PASSING_REPO)
    # Force a DIFFERENT hash seed in the child so any set-order dependence would surface.
    env = {**_os_environ(), "PYTHONHASHSEED": "12345"}
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    child_key = proc.stdout.strip().splitlines()[-1]
    assert child_key == here, (
        f"key not stable across processes: parent={here} child={child_key}\n"
        f"(a set/dict-order or hash-seed dependence leaked into the key)")
    print("PASS test_key_is_stable_across_a_fresh_subprocess")


def _os_environ():
    import os
    return dict(os.environ)


# --------------------------------------------------------------------------------------------
# 2. Cache behavior — hit returns the exact stored verdict; None never memoizes.
# --------------------------------------------------------------------------------------------
def test_cache_none_always_calls_run_real():
    """cache=None: run_real is called EVERY time; no memoization (byte-identical to no cache)."""
    task, files = _base_task(), _files()
    calls = {"n": 0}

    def run_real():
        calls["n"] += 1
        return normalize_verdict(True, [("python test_parser.py", True)])

    v1, hit1 = cached_verify(task, files, run_real, cache=None)
    v2, hit2 = cached_verify(task, files, run_real, cache=None)
    assert hit1 is False and hit2 is False, "cache=None must never report a hit"
    assert calls["n"] == 2, "cache=None must call run_real on every call"
    assert v1 == v2 == {"passed": True, "per_check": [["python test_parser.py", True]], "total": 0.0}
    print("PASS test_cache_none_always_calls_run_real")


def test_cache_hit_returns_exact_stored_verdict_and_counts():
    """First call misses + runs + stores; second call HITS, returns the exact verdict, no re-run."""
    task, files = _base_task(), _files()
    cache = VerifyCache()
    calls = {"n": 0}
    real_verdict = normalize_verdict(True, [("python test_parser.py", True)])

    def run_real():
        calls["n"] += 1
        return real_verdict

    v1, hit1 = cached_verify(task, files, run_real, cache=cache)
    assert hit1 is False and calls["n"] == 1, "first call must miss and execute"
    assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 0

    v2, hit2 = cached_verify(task, files, run_real, cache=cache)
    assert hit2 is True, "second identical call must be served from cache"
    assert calls["n"] == 1, "a cache hit must NOT re-run run_real"
    assert v2 == v1 == real_verdict, "a hit must return the EXACT stored verdict"
    assert cache.stats()["hits"] == 1, "a hit must increment hits"
    assert cache.stats()["entries"] == 1

    # A DIFFERENT key (one file byte changed) misses again and executes.
    v3, hit3 = cached_verify(task, {"parser.py": "x = 999\n"}, run_real, cache=cache)
    assert hit3 is False and calls["n"] == 2, "a different key must miss and execute"
    assert cache.stats()["entries"] == 2
    print("PASS test_cache_hit_returns_exact_stored_verdict_and_counts")


def test_get_put_and_stats_direct():
    """Direct get/put surface: miss then hit, membership probe does not perturb stats."""
    cache = VerifyCache()
    assert cache.get("nope") is None and cache.stats()["misses"] == 1
    verdict = {"passed": False, "per_check": [["c", False]]}
    cache.put("k", verdict)
    assert ("k" in cache) is True  # __contains__ must NOT count as a hit
    assert cache.stats()["hits"] == 0, "membership probe must not increment hits"
    assert cache.get("k") == verdict and cache.stats()["hits"] == 1
    assert len(cache) == 1
    print("PASS test_get_put_and_stats_direct")


def test_disk_persistence_round_trips_best_effort():
    """put() persists; a fresh VerifyCache on the same dir loads the stored verdict; junk is ignored."""
    import tempfile
    d = tempfile.mkdtemp(prefix="forgeloop-vcache-")
    c1 = VerifyCache(persist_dir=d)
    key = verdict_key(_base_task(), _files())
    verdict = normalize_verdict(True, [("python test_parser.py", True)])
    c1.put(key, verdict)

    # Fresh cache over the same dir must load the persisted verdict and serve it as a HIT.
    c2 = VerifyCache(persist_dir=d)
    assert c2.get(key) == verdict, "persisted verdict must round-trip through disk"
    assert c2.stats()["hits"] == 1

    # Best-effort: a corrupt cache file must NOT raise, just start cold.
    (Path(d) / "verify_cache.json").write_text("{ this is not json", encoding="utf-8")
    c3 = VerifyCache(persist_dir=d)  # must not raise
    assert len(c3) == 0, "a corrupt cache file must be ignored (start cold), never crash"
    print("PASS test_disk_persistence_round_trips_best_effort")


# --------------------------------------------------------------------------------------------
# 3. REAL LocalSandbox round-trip — a second identical verify is served from cache with the
#    SAME (passed, per_check) the real run produced. This is the thesis in action.
# --------------------------------------------------------------------------------------------
def _real_run(task, sandbox, files) -> dict:
    """Perform the ACTUAL real verify and return a {passed, per_check} verdict.

    Mirrors what run_verifier produces: materialize the files, run the real verifier, and build the
    per_check contract (non-setup checks only), exactly as RewardResult.per_check would.
    """
    from forgeloop.runtime.patch_apply import materialize_files
    from forgeloop.verifiers.command_verifier import run_verifier

    sandbox.reset()
    materialize_files(Path(sandbox.workspace), files, task.allowed_paths, task.forbidden_paths)
    checks, passed = run_verifier(sandbox, task)
    per_check = [(c.command, c.passed) for c in checks if not c.is_setup]
    return normalize_verdict(passed, per_check)


def test_real_sandbox_second_verify_served_from_cache():
    """A real green solution verified twice: run #1 executes; run #2 is a cache hit with the SAME
    (passed, per_check) — proving the cache replays a PRIOR REAL verdict, not an approximation."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox

    task = _base_task()
    # The known-good passing parser.py content (base is GREEN under `python test_parser.py`).
    good = (ROOT / "examples" / "passing_repo" / "parser.py").read_text(encoding="utf-8")
    files = {"parser.py": good}

    sandbox = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-vcache-real-")))
    sandbox.prepare()
    cache = VerifyCache()

    v1, hit1 = cached_verify(task, files, lambda: _real_run(task, sandbox, files), cache=cache)
    assert hit1 is False, "first real verify must execute (miss)"
    assert v1["passed"] is True, f"passing_repo green solution must pass: {v1}"
    assert v1["per_check"] == [["python test_parser.py", True]], v1["per_check"]

    # Second identical verify: MUST be a cache hit, returning the SAME real verdict, WITHOUT
    # touching the sandbox again. We prove run_real is not called by pointing it at a poisoned thunk.
    def _must_not_run():
        raise AssertionError("run_real was called on what should have been a cache hit")

    v2, hit2 = cached_verify(task, files, _must_not_run, cache=cache)
    assert hit2 is True, "second identical verify must be served from cache"
    assert v2 == v1, "the cached verdict must be byte-identical to the real one"
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1

    # Cross-check: the key we computed equals what a fresh key computation yields for these inputs.
    assert verdict_key(task, files) in cache, "the stored key must match a fresh verdict_key"
    print("PASS test_real_sandbox_second_verify_served_from_cache")


def test_real_sandbox_cache_key_distinguishes_pass_from_fail():
    """A failing solution keys DIFFERENTLY from the passing one and is memoized as its own FAIL.

    This guards the completeness thesis end-to-end: two genuinely different executions (a green
    solution and a broken one) never collide on the same key, so a hit can only ever replay the
    verdict that truly belongs to that exact code."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox

    task = _base_task()
    good = (ROOT / "examples" / "passing_repo" / "parser.py").read_text(encoding="utf-8")
    bad = "def parse(text):\n    return 'wrong'\n"  # breaks the assertions in test_parser.py

    sandbox = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-vcache-real2-")))
    sandbox.prepare()
    cache = VerifyCache()

    vg, _ = cached_verify(task, {"parser.py": good},
                          lambda: _real_run(task, sandbox, {"parser.py": good}), cache=cache)
    vb, _ = cached_verify(task, {"parser.py": bad},
                          lambda: _real_run(task, sandbox, {"parser.py": bad}), cache=cache)
    assert vg["passed"] is True, vg
    assert vb["passed"] is False, "a broken parser must FAIL the real checks"
    assert verdict_key(task, {"parser.py": good}) != verdict_key(task, {"parser.py": bad})
    assert cache.stats()["entries"] == 2, "pass and fail must occupy distinct cache entries"
    print("PASS test_real_sandbox_cache_key_distinguishes_pass_from_fail")


# --------------------------------------------------------------------------------------------
# 4. Purity — pure stdlib, no torch/numpy (mirrors tests/test_reward_dense.py).
# --------------------------------------------------------------------------------------------
def test_import_is_pure_stdlib_no_torch():
    """Importing verify_cache must not drag in torch/numpy — checked in a FRESH interpreter."""
    probe = (
        "import sys; "
        "from forgeloop.verifiers import verify_cache; "
        "assert 'torch' not in sys.modules, 'verify_cache import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'verify_cache import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "verify_cache import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_key_is_stable_for_identical_inputs()
    test_key_changes_on_single_file_byte()
    test_key_changes_on_each_verifier_field()
    test_key_changes_on_base_commit_and_language()
    test_key_changes_on_timeout_seconds()
    test_key_changes_on_deterministic_env()
    test_key_is_stable_across_a_fresh_subprocess()
    test_cache_none_always_calls_run_real()
    test_cache_hit_returns_exact_stored_verdict_and_counts()
    test_get_put_and_stats_direct()
    test_disk_persistence_round_trips_best_effort()
    test_real_sandbox_second_verify_served_from_cache()
    test_real_sandbox_cache_key_distinguishes_pass_from_fail()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
