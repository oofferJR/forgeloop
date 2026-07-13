"""OFFLINE unit tests for GRESO pre-rollout skipping (arxiv 2506.02177) — forgeloop/training/greso.py.

PURE stdlib target: greso imports only the standard library (the lazy dapo import is itself pure), so
these tests run with ZERO ML deps (no torch/numpy). We test directly over synthetic reward groups —
the exact per-task GRPO reward vectors the trainer would feed after each rollout:

  * GresoHistory: z accumulates over CONSECUTIVE degenerate groups and RESETS to 0 on an informative
    one; invalidate clears a task's history; to_dict/from_dict round-trips the state.
  * The collapse decision DELEGATES to dapo.is_degenerate_group (monkeypatch proof — one definition).
  * skip_probability: 0 at z=0, monotone non-decreasing in z, strictly < 1 for finite z (floor).
  * p_e validation: 0, negative, and > 1 all raise (never clamp — permanent abandonment is forbidden).
  * select_tasks: partitions in input order, deterministic under a fixed seed, z=0 tasks always kept,
    and a seeded statistical check that the exploration floor guarantees eventual revisit.
  * import boundary: importing greso does NOT drag in torch/numpy.

Runnable as `python tests/test_greso.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import dapo, greso  # noqa: E402
from forgeloop.training.greso import (  # noqa: E402
    GresoHistory,
    select_tasks,
    skip_probability,
)

MIXED = [10.0, 0.0, 5.0]      # informative group (real spread -> non-zero advantage)
ALL_FAIL = [0.0, 0.0, 0.0]    # collapsed (zero variance)
ALL_PASS = [10.0, 10.0, 10.0]  # collapsed (zero variance)


def test_import_is_pure_stdlib_no_torch():
    """greso must be importable with zero ML deps — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter (subprocess) so the result is independent of what this pytest
    process already imported — the honest test of the purity contract."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import greso; "
        "assert 'torch' not in sys.modules, 'greso import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'greso import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "greso import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_z_accumulates_and_resets():
    """z counts CONSECUTIVE degenerate epochs per task_id and resets to 0 on an informative group."""
    h = GresoHistory()
    # Never-seen task -> z 0.
    assert h.z("t1") == 0

    # Consecutive collapsed groups accumulate (all-fail and all-pass both count).
    assert h.record("t1", ALL_FAIL) == 1
    assert h.record("t1", ALL_PASS) == 2
    assert h.record("t1", ALL_FAIL) == 3
    assert h.z("t1") == 3

    # An informative (mixed) group RESETS the streak — consecutive, not cumulative.
    assert h.record("t1", MIXED) == 0
    assert h.z("t1") == 0
    # And it re-accumulates from scratch afterward.
    assert h.record("t1", ALL_FAIL) == 1
    assert h.z("t1") == 1

    # Tasks are independent, keyed by stable task_id.
    assert h.record("t2", ALL_FAIL) == 1
    assert h.z("t1") == 1 and h.z("t2") == 1
    print("PASS test_z_accumulates_and_resets")


def test_collapse_definition_delegates_to_dapo():
    """The zero-variance decision must be dapo.is_degenerate_group — ONE definition, monkeypatch proof.

    We monkeypatch dapo.is_degenerate_group with a spy that records its calls and inverts nothing;
    record() must (a) call it with the exact rewards+eps and (b) follow whatever it answers. If greso
    re-implemented the check locally, the spy would never fire."""
    calls = []
    real = dapo.is_degenerate_group

    def spy(rewards, eps=1e-6):
        calls.append((list(rewards), eps))
        return real(rewards, eps)

    dapo.is_degenerate_group = spy
    try:
        h = GresoHistory()
        h.record("t1", ALL_FAIL)
        h.record("t1", MIXED, eps=5e-4)
        assert calls == [(ALL_FAIL, 1e-6), (MIXED, 5e-4)], calls

        # And the verdict is OBEYED: force "always degenerate" and a mixed group must still bump z.
        dapo.is_degenerate_group = lambda rewards, eps=1e-6: True
        assert h.record("t1", MIXED) == 1  # spy said degenerate -> z incremented despite real spread
        # Force "never degenerate" and an all-fail group must reset z.
        dapo.is_degenerate_group = lambda rewards, eps=1e-6: False
        assert h.record("t1", ALL_FAIL) == 0
    finally:
        dapo.is_degenerate_group = real
    print("PASS test_collapse_definition_delegates_to_dapo")


def test_skip_probability_monotone_in_z_with_floor():
    """p_skip = 1 - p_e**z: 0 at z<=0, monotone non-decreasing in z, strictly < 1 for finite z."""
    p_e = 0.9
    assert skip_probability(0, p_e) == 0.0
    assert skip_probability(-3, p_e) == 0.0  # defensive: no negative-z weirdness
    assert abs(skip_probability(1, p_e) - 0.1) < 1e-12
    assert abs(skip_probability(2, p_e) - (1 - 0.81)) < 1e-12

    prev = -1.0
    for z in range(0, 200):
        p = skip_probability(z, p_e)
        assert 0.0 <= p < 1.0, (z, p)  # STRICTLY below 1 — the exploration floor
        assert p >= prev, ("not monotone", z, p, prev)
        prev = p

    # p_e == 1.0 is legal and means never skip (p_skip identically 0).
    assert skip_probability(50, 1.0) == 0.0
    print("PASS test_skip_probability_monotone_in_z_with_floor")


def test_p_e_validation_raises():
    """p_e must be in (0, 1] STRICTLY > 0: 0, negative, and > 1 all raise ValueError (never clamp)."""
    h = GresoHistory()
    for bad in (0.0, -0.5, -1, 1.5, 2.0):
        try:
            skip_probability(3, bad)
            raise AssertionError(f"skip_probability accepted p_e={bad!r}")
        except ValueError:
            pass
        try:
            select_tasks(["t1"], h, p_e=bad, seed=0)
            raise AssertionError(f"select_tasks accepted p_e={bad!r}")
        except ValueError:
            pass
    print("PASS test_p_e_validation_raises")


def test_select_tasks_partitions_in_order_and_z0_always_kept():
    """kept+skipped partition task_ids in input order; a z==0 task is NEVER skipped."""
    h = GresoHistory()
    for _ in range(30):  # long streak -> t_hot has high p_skip
        h.record("t_hot", ALL_FAIL)
    tasks = ["a", "t_hot", "b", "t_hot", "c"]

    kept, skipped, report = select_tasks(tasks, h, p_e=0.9, seed=123)
    # Partition: disjoint by position, union (as multiset, order preserved within each) == input.
    assert len(kept) + len(skipped) == len(tasks)
    assert sorted(kept + skipped) == sorted(tasks)
    # Fresh tasks (z=0) are ALWAYS kept, whatever the RNG does.
    for t in ("a", "b", "c"):
        assert t in kept, (t, kept, skipped)
    # Report shape: input order, honest fields.
    assert report["n_tasks"] == 5 and report["n_kept"] == len(kept)
    assert report["n_skipped"] == len(skipped) and report["p_e"] == 0.9
    assert [r["task_id"] for r in report["per_task"]] == tasks
    for r in report["per_task"]:
        assert r["z"] == h.z(r["task_id"])
        assert abs(r["p_skip"] - skip_probability(r["z"], 0.9)) < 1e-12
        assert r["skipped"] == (r["task_id"] in skipped) or r["task_id"] == "t_hot"
    # z==0 rows must report p_skip 0 and skipped False.
    for r in report["per_task"]:
        if r["z"] == 0:
            assert r["p_skip"] == 0.0 and r["skipped"] is False

    # Empty input -> valid empty selection.
    kept0, skipped0, report0 = select_tasks([], h, p_e=0.9, seed=0)
    assert kept0 == [] and skipped0 == [] and report0["n_tasks"] == 0
    print("PASS test_select_tasks_partitions_in_order_and_z0_always_kept")


def test_select_tasks_deterministic_under_fixed_seed():
    """Same inputs + same seed -> byte-identical (kept, skipped, report); different seed may differ."""
    h = GresoHistory()
    for _ in range(3):
        h.record("hot", ALL_FAIL)
    h.record("warm", ALL_PASS)
    tasks = ["hot", "warm", "cold"] * 10

    a = select_tasks(tasks, h, p_e=0.5, seed=42)
    b = select_tasks(tasks, h, p_e=0.5, seed=42)
    assert a == b, "fixed seed must be fully deterministic"

    # Sanity: some seed produces a different partition (the draw is real, not constant).
    outcomes = {tuple(select_tasks(tasks, h, p_e=0.5, seed=s)[0]) for s in range(20)}
    assert len(outcomes) > 1, "selection never varied across seeds — RNG not actually used?"
    print("PASS test_select_tasks_deterministic_under_fixed_seed")


def test_exploration_floor_guarantees_eventual_revisit():
    """Seeded statistical check: even a LONG-collapsed task is kept ~p_e**z of the time, never never.

    With z=10 and p_e=0.9 the keep probability is 0.9**10 ~= 0.3487. Over 2000 independent seeded
    epochs the empirical keep rate must be (a) > 0 — eventual revisit is GUARANTEED in expectation —
    and (b) close to the analytic floor (a loose +-0.05 band; deterministic given the seeds)."""
    h = GresoHistory()
    for _ in range(10):
        h.record("stuck", ALL_FAIL)
    assert h.z("stuck") == 10
    expect_keep = 0.9 ** 10  # ~0.3487 — strictly positive: the floor

    n = 2000
    kept_count = 0
    first_kept = None
    for s in range(n):
        kept, _, _ = select_tasks(["stuck"], h, p_e=0.9, seed=s)
        if kept:
            kept_count += 1
            if first_kept is None:
                first_kept = s
    rate = kept_count / n
    assert kept_count > 0, "task was NEVER revisited — exploration floor broken"
    assert first_kept is not None and first_kept < 50, ("revisit came implausibly late", first_kept)
    assert abs(rate - expect_keep) < 0.05, (rate, expect_keep)
    print("PASS test_exploration_floor_guarantees_eventual_revisit")


def test_invalidate_clears_history():
    """invalidate(task_id) forgets the streak (verifier/difficulty mutated); idempotent on unknowns."""
    h = GresoHistory()
    for _ in range(7):
        h.record("t1", ALL_FAIL)
    h.record("t2", ALL_FAIL)
    assert h.z("t1") == 7

    h.invalidate("t1")
    assert h.z("t1") == 0            # back to never-seen
    assert h.z("t2") == 1            # other tasks untouched
    # An invalidated task is always kept next selection (z=0 -> p_skip 0).
    kept, skipped, _ = select_tasks(["t1"], h, p_e=0.9, seed=0)
    assert kept == ["t1"] and skipped == []
    # Idempotent / unknown task -> no-op, no raise.
    h.invalidate("t1")
    h.invalidate("never_seen")
    assert h.z("t1") == 0
    print("PASS test_invalidate_clears_history")


def test_dict_round_trip():
    """to_dict/from_dict round-trips the state (json-serializable) and behaves identically after."""
    import json

    h = GresoHistory()
    for _ in range(4):
        h.record("t1", ALL_FAIL)
    h.record("t2", ALL_PASS)
    h.record("t3", MIXED)  # z 0, but present in the store

    snap = h.to_dict()
    # Genuinely json-serializable (the persistent store writes json).
    snap2 = json.loads(json.dumps(snap))
    h2 = GresoHistory.from_dict(snap2)
    assert h2.z("t1") == 4 and h2.z("t2") == 1 and h2.z("t3") == 0
    assert h2.to_dict() == snap

    # The restored history keeps evolving correctly.
    assert h2.record("t1", ALL_FAIL) == 5
    assert h2.record("t2", MIXED) == 0

    # Selection is identical from original vs round-tripped state (same z everywhere).
    h3 = GresoHistory.from_dict(h.to_dict())
    tasks = ["t1", "t2", "t3"]
    assert select_tasks(tasks, h, seed=7) == select_tasks(tasks, h3, seed=7)

    # Missing/empty payloads tolerated.
    assert GresoHistory.from_dict({}).z("x") == 0
    assert GresoHistory.from_dict(None).z("x") == 0  # type: ignore[arg-type]
    print("PASS test_dict_round_trip")


def test_record_epoch_and_epoch_verdict():
    """REGRESSION (Batch-10 review): z counts consecutive zero-variance EPOCHS, not per-batch
    reward calls — record_epoch is the epoch-level primitive and epoch_verdict reduces a run's
    many per-group verdicts to ONE (degenerate iff at least one group AND all collapsed)."""
    h = GresoHistory()
    assert h.record_epoch("t1", True) == 1
    assert h.record_epoch("t1", True) == 2
    assert h.record_epoch("t1", False) == 0  # informative epoch resets, same as record()

    # record() must still delegate: one degenerate group == one epoch via either path.
    h2 = GresoHistory()
    h2.record("t1", ALL_FAIL)
    assert h2.z("t1") == 1  # z==1 after one degenerate epoch

    # epoch_verdict: ALL groups collapsed -> degenerate; ANY informative group -> not; [] -> not.
    assert greso.epoch_verdict([True, True, True]) is True
    assert greso.epoch_verdict([True, False, True]) is False
    assert greso.epoch_verdict([]) is False
    assert greso.epoch_verdict([True]) is True

    # The run-level pattern train_grpo uses: 8 per-batch degenerate groups in ONE run bump z by
    # exactly 1 (per-call recording would have jumped z to 8 -> p_skip 0.57 after a single run).
    h3 = GresoHistory()
    verdicts = [True] * 8
    h3.record_epoch("task", greso.epoch_verdict(verdicts))
    assert h3.z("task") == 1, h3.z("task")
    print("PASS test_record_epoch_and_epoch_verdict")


def test_draw_counter_persists_and_corrupt_store_tolerated():
    """REGRESSION (Batch-10 review): the per-run draw counter round-trips through the persistent
    store (fresh randomness per run needs run-varying state), and from_dict tolerates a corrupt
    store (non-int z values skipped, bad counter -> 0) instead of raising into training."""
    h = GresoHistory()
    assert h.n_draws == 0
    assert h.bump_draws() == 1
    assert h.bump_draws() == 2
    h.record("t1", ALL_FAIL)

    snap = h.to_dict()
    assert snap["n_draws"] == 2, snap
    h2 = GresoHistory.from_dict(snap)
    assert h2.n_draws == 2 and h2.z("t1") == 1
    assert h2.bump_draws() == 3  # keeps counting from the restored value

    # Old-format stores (no n_draws) load fine at 0.
    legacy = GresoHistory.from_dict({"z": {"t1": 4}})
    assert legacy.n_draws == 0 and legacy.z("t1") == 4

    # Corrupt store: non-int z entries are skipped (never raised on), bad counter falls back to 0.
    corrupt = GresoHistory.from_dict({"z": {"ok": 3, "bad": "not-an-int", "none": None},
                                      "n_draws": "garbage"})
    assert corrupt.z("ok") == 3 and corrupt.z("bad") == 0 and corrupt.z("none") == 0
    assert corrupt.n_draws == 0
    print("PASS test_draw_counter_persists_and_corrupt_store_tolerated")


def test_default_p_e_constant():
    """The module default p_e is the documented ~0.9 and is itself a valid floor."""
    assert greso.DEFAULT_P_E == 0.9
    assert skip_probability(1) == skip_probability(1, greso.DEFAULT_P_E)
    print("PASS test_default_p_e_constant")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_z_accumulates_and_resets()
    test_collapse_definition_delegates_to_dapo()
    test_skip_probability_monotone_in_z_with_floor()
    test_p_e_validation_raises()
    test_select_tasks_partitions_in_order_and_z0_always_kept()
    test_select_tasks_deterministic_under_fixed_seed()
    test_exploration_floor_guarantees_eventual_revisit()
    test_invalidate_clears_history()
    test_dict_round_trip()
    test_record_epoch_and_epoch_verdict()
    test_draw_counter_persists_and_corrupt_store_tolerated()
    test_default_p_e_constant()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
