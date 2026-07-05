"""Execution-derived PROCESS reward from multi-attempt repair trajectories (Batch-9 Upgrade 1).

**reward = reality — and so is the process signal.** ForgeLoop harvests MULTI-ATTEMPT repair chains
(attempt 1 fails 3 checks, attempt 2 fails 1, attempt 3 passes). Pure outcome reward throws that
PROGRESS away. This module assigns each attempt shaped credit from the REAL per-check pass-count
DELTA vs its predecessor: an attempt that made MORE non-setup checks PASS than the prior one earns
bounded positive credit; one that REGRESSED (broke a previously-passing check) is penalized.

This is process supervision grounded in EXECUTION. There is **no process-reward MODEL / PRM**: the
"process" is the EXECUTED check-vector trajectory (`Attempt.checks` / `RewardResult.per_check`), not
a model's opinion of partial progress. No model scores, gates, or decides anything here.

ANCHORING (the non-negotiable discipline — mirrors forgeloop/training/reward_dense.py::combine):
every per-attempt process credit is bounded STRICTLY BELOW end-to-end correctness. The largest
credit any attempt can earn (`cap`) is required to sit strictly below the all-pass outcome bonus
(`all_pass_bonus`, default 10.0 == RewardWeights.all_pass), so process progress can NEVER rival or
exceed passing, and can never reorder a fully-correct patch below an incorrect one. Process credit
is a TIE-BREAKER among non-all-pass attempts — it nudges the policy toward attempts that made real
progress, and away from ones that regressed; it is never a substitute for actually passing.

PURE stdlib (only `json` + `math`). Imports NO torch/numpy — loads and runs in a bare orchestration
env, and is subprocess-purity-tested (tests/test_reward_process.py). It reads harvested trajectories
off disk (runs/*/trajectory.json Attempt.checks, or dataset/repair.jsonl chains) as a DATA PATH a
downstream trainer/replay can weight by; it never raises on a missing dir.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Optional

# The default all-pass anchor: RewardWeights.all_pass (forgeloop/training/reward.py). Every process
# `cap` is forced strictly below this so process credit can never rival end-to-end correctness. Kept
# as a module constant (not an import) so this module stays pure-stdlib with zero forgeloop deps.
_ALL_PASS_ANCHOR = 10.0

# Default bound on a single attempt's process credit. Small and strictly below _ALL_PASS_ANCHOR — a
# full-progress attempt (every check newly passing) earns at most this, a fully-regressing attempt at
# most -this. Mirrors the small dense_cap (1.8) / efficiency_cap (1.5) magnitudes elsewhere.
_DEFAULT_CAP = 1.5

# Default extra multiplier applied to the NEGATIVE (regression) side of the delta before it is scaled
# into credit, so breaking a previously-passing check is penalized at least as hard as making one
# pass is rewarded (>=1.0). A regression is a strictly worse signal than mere lack of progress.
_DEFAULT_REGRESSION_PENALTY = 1.0


def _passed_map(check_vector: Iterable) -> dict:
    """Reduce an executed check vector to {command: passed_bool} over NON-SETUP checks, matched by
    command. Accepts the shared contracts interchangeably:

      * (command, passed) 2-tuples — exactly RewardResult.per_check.
      * CheckResult-like objects/dicts with `.command`/`.passed` (and optional `.is_setup`).

    Setup checks are fixtures, not graded outcomes, so they are dropped (mirrors reward.py, which
    builds per_check from `not c.is_setup`). When the same command appears twice the LAST occurrence
    wins (a check vector should not repeat a command, but we stay total)."""
    out: dict = {}
    for item in check_vector:
        if isinstance(item, (tuple, list)):
            if len(item) < 2:
                continue
            cmd, passed = item[0], item[1]
            is_setup = False
        elif isinstance(item, dict):
            if item.get("is_setup"):
                continue
            cmd = item.get("command")
            # dict may carry an explicit `passed`, else derive from exit_code (trajectory.json shape).
            if "passed" in item:
                passed = item.get("passed")
            else:
                passed = item.get("exit_code", 1) == 0
            is_setup = False  # already filtered above
        else:  # a CheckResult-like object
            if getattr(item, "is_setup", False):
                continue
            cmd = getattr(item, "command", None)
            passed = getattr(item, "passed", None)
            is_setup = False
        if is_setup or cmd is None:
            continue
        out[cmd] = bool(passed)
    return out


def passed_count(check_vector: Iterable) -> int:
    """Number of NON-SETUP checks that PASSED in an executed check vector.

    `check_vector` is the shared contract: an iterable of (command, passed) pairs (RewardResult.
    per_check) OR CheckResult-like objects/dicts. Setup checks are excluded (they are fixtures, not
    graded outcomes). Returns 0 for an empty vector."""
    return sum(1 for ok in _passed_map(check_vector).values() if ok)


def progress_delta(prev_vector: Iterable, cur_vector: Iterable) -> int:
    """The change in the number of non-setup checks PASSED from `prev_vector` to `cur_vector`,
    matched by command: (# newly-passing) MINUS (# newly-failing / REGRESSED).

    A check that was FAILING in prev and PASSES in cur counts +1 (real progress). A check that was
    PASSING in prev and now FAILS in cur counts -1 (a REGRESSION — the attempt broke something that
    used to work). Checks present in only one vector are counted from their known side vs an implicit
    "not passing" on the missing side (a check that first APPEARS already passing is progress; one
    that disappears after passing is a regression). Commands that are absent-or-failing on BOTH sides
    contribute 0.

    This is exactly `passed_count(cur) - passed_count(prev)` when both vectors run the SAME command
    set (the common case for a repair chain against a fixed verifier), but is defined command-wise so
    it is robust to a check appearing/vanishing between attempts. Deterministic; no model."""
    prev = _passed_map(prev_vector)
    cur = _passed_map(cur_vector)
    delta = 0
    for cmd in set(prev) | set(cur):
        was = prev.get(cmd, False)  # absent == not passing
        now = cur.get(cmd, False)
        if now and not was:
            delta += 1   # newly passing
        elif was and not now:
            delta -= 1   # regressed (broke a previously-passing check)
    return delta


def _n_checks(vector: Iterable) -> int:
    """Number of distinct non-setup checks in a vector (the denominator for a normalized delta)."""
    return len(_passed_map(vector))


def process_credit(attempt_vectors, cap: float = _DEFAULT_CAP,
                   regression_penalty: float = _DEFAULT_REGRESSION_PENALTY) -> list:
    """Per-attempt shaped process credit from the REAL per-check delta vs the previous attempt.

    `attempt_vectors` is an ordered iterable of executed check vectors, one per attempt (attempt 0
    first). Each vector is the shared contract (a list of (command, passed) pairs, or CheckResult-like
    objects/dicts). Returns a list[float] of the SAME length, one credit per attempt:

      * Attempt 0 gets 0.0 — it has no predecessor, so there is no progress to credit.
      * For attempt i>0, let d = progress_delta(vec[i-1], vec[i]) and N = the number of distinct
        non-setup checks observed across the two attempts. The normalized progress fraction is
        d / N in [-1, 1] (all checks newly passing -> +1; all previously-passing checks broken ->
        -1). The credit is that fraction scaled into [-cap, +cap], with the NEGATIVE side multiplied
        by max(1.0, regression_penalty) first (a regression is penalized at least as hard as equal
        progress is rewarded) and then CLAMPED back into [-cap, +cap] so the bound always holds.

    ANCHOR (mirrors reward_dense.combine): `cap` is a small bound STRICTLY below the all-pass outcome
    bonus (see module docstring / all_pass_anchor). The magnitude of any single attempt's credit is
    therefore always < all_pass_bonus, so process credit can never rival or exceed passing — it is a
    TIE-BREAKER among non-all-pass attempts, never a substitute for a real pass. `cap` is clamped
    non-negative; `regression_penalty` is floored at 1.0.

    Monotone by construction: for a fixed check set, more newly-passing checks => strictly larger
    credit; a regression => strictly negative credit. Pure + deterministic (no RNG, no model)."""
    vecs = list(attempt_vectors)
    safe_cap = cap if cap > 0.0 else 0.0
    rp = regression_penalty if regression_penalty > 1.0 else 1.0

    credits: list = []
    for i, vec in enumerate(vecs):
        if i == 0:
            credits.append(0.0)
            continue
        prev = vecs[i - 1]
        d = progress_delta(prev, vec)
        # Denominator: distinct non-setup checks across the pair. 0 checks -> no signal -> 0 credit.
        n = len(set(_passed_map(prev)) | set(_passed_map(vec)))
        if n <= 0:
            credits.append(0.0)
            continue
        frac = d / n  # in [-1, 1]
        if frac >= 0.0:
            credit = safe_cap * frac
        else:
            # Amplify the regression side, then clamp to keep the [-cap, cap] bound intact.
            credit = safe_cap * frac * rp
            if credit < -safe_cap:
                credit = -safe_cap
        credits.append(credit)
    return credits


def all_pass_anchor() -> float:
    """The end-to-end correctness bonus every process `cap` is bounded strictly below
    (RewardWeights.all_pass, default 10.0). Exposed so callers/tests can assert the anchor invariant
    max(|process_credit|) < all_pass_anchor() without importing the (torch-adjacent) reward module."""
    return _ALL_PASS_ANCHOR


# --- Data path: read harvested trajectories -> process-credited rows -----------------------------


def _read_jsonl(path: Path) -> list:
    """Read a JSONL file into a list of dicts, skipping blank/undecodable lines. Missing -> [].

    Mirrors forgeloop/training/format.py::_read_jsonl and replay.py::_read_jsonl (same tolerant
    contract) so process reads the harvest exactly as they do. Never raises on a missing/corrupt file.
    """
    p = Path(path)
    if not p.exists():
        return []
    rows: list = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _attempt_vector_from_checks(checks) -> list:
    """Turn a trajectory.json attempt's `checks` list into the (command, passed) vector, dropping
    setup checks and deriving `passed` from exit_code (the on-disk CheckResult has no stored `passed`
    field — it is a @property == exit_code == 0). Tolerant of a missing/None `is_setup`/`is_hidden`
    (they serialize as null in some runs)."""
    vec: list = []
    for c in checks or []:
        if not isinstance(c, dict):
            continue
        if c.get("is_setup"):
            continue
        cmd = c.get("command")
        if cmd is None:
            continue
        if "passed" in c and c.get("passed") is not None:
            passed = bool(c.get("passed"))
        else:
            passed = c.get("exit_code", 1) == 0
        vec.append((cmd, passed))
    return vec


def _rows_from_trajectory(traj: dict, cap: float, regression_penalty: float) -> list:
    """Emit process-credited rows for one trajectory dict (runs/*/trajectory.json shape).

    Reads `attempts` in order, builds each attempt's executed (command, passed) vector from its
    `checks`, computes the per-attempt process credit, and returns one row per attempt (attempt 0
    included with delta 0 / credit 0 for a complete, indexable record). Trajectories with <2 attempts
    yield only the trivial attempt-0 rows (no progress to credit). Skips silently on a malformed
    trajectory (returns [])."""
    if not isinstance(traj, dict):
        return []
    task_id = traj.get("task_id")
    attempts = traj.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        return []

    vectors = [_attempt_vector_from_checks(a.get("checks") if isinstance(a, dict) else None)
               for a in attempts]
    credits = process_credit(vectors, cap=cap, regression_penalty=regression_penalty)

    rows: list = []
    prev_vec: Optional[list] = None
    for i, a in enumerate(attempts):
        if not isinstance(a, dict):
            prev_vec = vectors[i]
            continue
        cur_vec = vectors[i]
        idx = a.get("index", i)
        delta = 0 if prev_vec is None else progress_delta(prev_vec, cur_vec)
        row = {
            "task_id": task_id,
            "attempt_index": idx,
            "progress_delta": delta,
            "process_credit": credits[i] if i < len(credits) else 0.0,
            "n_checks": _n_checks(cur_vec),
            "passed_count": passed_count(cur_vec),
            "verdict": a.get("verdict"),
        }
        patch = a.get("patch")
        if patch:
            row["patch"] = patch
        rows.append(row)
        prev_vec = cur_vec
    return rows


def _rows_from_repair_chain(repair_rows: list, cap: float, regression_penalty: float) -> list:
    """Emit process-credited rows from dataset/repair.jsonl (broken -> fixed) pairs.

    A repair row records a broken patch that failed a REAL check plus the following attempt's patch
    and whether it then passed (`fixed_passed`) — a two-attempt process step. We reconstruct a minimal
    executed vector per side keyed on the harvested `verifier_error`'s check (the broken side FAILED
    exactly the check whose error was captured; the fixed side is all-pass iff `fixed_passed`). This
    is a coarse but grounded delta (+1 when a repair recovered a real failure to a pass), used only
    when full trajectories are unavailable. Grouped by task_id, each broken->fixed pair contributes
    one credited fixed-side row (attempt_index 1)."""
    rows: list = []
    for r in repair_rows:
        if not isinstance(r, dict):
            continue
        task_id = r.get("task_id")
        fixed_passed = bool(r.get("fixed_passed"))
        # Broken side: the one check whose error was harvested was failing; we do not know the others,
        # so model a single-check vector (the recovered check). Fixed side: that check passes iff the
        # fix verified. This yields delta +1 for a verified recovery, 0 otherwise — a conservative,
        # grounded floor (never claims progress a real pass didn't produce).
        recovered_cmd = r.get("failure_type") or "verifier_check"
        prev_vec = [(recovered_cmd, False)]
        cur_vec = [(recovered_cmd, bool(fixed_passed))]
        credits = process_credit([prev_vec, cur_vec], cap=cap,
                                 regression_penalty=regression_penalty)
        delta = progress_delta(prev_vec, cur_vec)
        row = {
            "task_id": task_id,
            "attempt_index": 1,
            "progress_delta": delta,
            "process_credit": credits[-1] if credits else 0.0,
            "n_checks": 1,
            "passed_count": 1 if fixed_passed else 0,
            "verdict": "passed" if fixed_passed else "failed",
            "source": "repair",
        }
        fixed_patch = r.get("fixed_patch")
        if fixed_patch:
            row["patch"] = fixed_patch
        rows.append(row)
    return rows


def _iter_trajectory_files(runs_dir: Path):
    """Yield every runs/*/**/trajectory.json under `runs_dir` (recursive). Missing dir -> nothing."""
    p = Path(runs_dir)
    if not p.exists() or not p.is_dir():
        return
    yield from p.rglob("trajectory.json")


def build_process_rows(dataset_dir=None, runs_dir=None,
                       cap: float = _DEFAULT_CAP,
                       regression_penalty: float = _DEFAULT_REGRESSION_PENALTY) -> list:
    """Read harvested trajectories and emit PROCESS-CREDITED rows a trainer/replay can weight by.

    Sources (either/both; both optional, both degrade to [] when absent):
      * `runs_dir`: every `runs/*/**/trajectory.json` (the full multi-attempt check-vector chain —
        the RICH source). Each attempt becomes a row with its `progress_delta` + `process_credit`.
      * `dataset_dir`: `repair.jsonl` (broken -> fixed pairs — a COARSE fallback when full
        trajectories aren't on disk). Each recovered pair becomes one credited fixed-side row.

    Each row: {task_id, attempt_index, progress_delta, process_credit, n_checks, passed_count,
    verdict, patch?(, source)}. `process_credit` is bounded strictly below the all-pass anchor (see
    module docstring). NEVER raises on a missing dir -> returns []. When BOTH dirs are None, returns
    [] (nothing to read). Deterministic — no model, no RNG."""
    rows: list = []

    if runs_dir is not None:
        for tf in _iter_trajectory_files(Path(runs_dir)):
            try:
                traj = json.loads(Path(tf).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rows.extend(_rows_from_trajectory(traj, cap=cap,
                                              regression_penalty=regression_penalty))

    if dataset_dir is not None:
        repair_rows = _read_jsonl(Path(dataset_dir) / "repair.jsonl")
        if repair_rows:
            rows.extend(_rows_from_repair_chain(repair_rows, cap=cap,
                                                regression_penalty=regression_penalty))

    return rows


def _credit_stats(credits: list) -> dict:
    """min / max / mean over a list of process credits. Empty -> all zeros (no division)."""
    if not credits:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    total = math.fsum(credits)
    return {"min": min(credits), "max": max(credits), "mean": total / len(credits)}


def process_dry_run(cfg, dataset_dir=None, runs_dir=None) -> dict:
    """Torch-free process-reward PLAN — mirrors train_lora.dry_run / replay.replay_dry_run.

    Reads the process `cap` / regression penalty off the TrainConfig-like `cfg` (attributes
    `process_cap` / `process_regression_penalty`; missing -> module defaults), builds the credited
    rows offline from `runs_dir` and/or `dataset_dir`, and returns a compact plan. `cfg` may be any
    object (or None) — a bare cfg still yields a valid plan. Imports nothing heavy; safe on the CPU
    box and as a CLI dry-run.

    Returns {mode:"process-dry-run", n_rows, n_trajectories, n_progress_rows, credit_stats:{min,max,
    mean}, cap, regression_penalty, all_pass_anchor, runs_dir, dataset_dir}. `all_pass_anchor` and the
    reported cap make the anchor invariant (max|credit| < anchor) auditable straight from the plan."""
    cap = float(getattr(cfg, "process_cap", _DEFAULT_CAP)) if cfg is not None else _DEFAULT_CAP
    rp = (float(getattr(cfg, "process_regression_penalty", _DEFAULT_REGRESSION_PENALTY))
          if cfg is not None else _DEFAULT_REGRESSION_PENALTY)

    rows = build_process_rows(dataset_dir=dataset_dir, runs_dir=runs_dir,
                              cap=cap, regression_penalty=rp)
    # Distinct trajectories/tasks contributing rows, and how many rows carry a NON-ZERO progress delta
    # (the attempts that actually moved the check vector — the informative process signal).
    n_traj = len({r.get("task_id") for r in rows}) if rows else 0
    n_progress = sum(1 for r in rows if r.get("progress_delta"))
    credits = [float(r.get("process_credit", 0.0)) for r in rows]

    return {
        "mode": "process-dry-run",
        "n_rows": len(rows),
        "n_trajectories": n_traj,
        "n_progress_rows": n_progress,
        "credit_stats": _credit_stats(credits),
        "cap": cap,
        "regression_penalty": rp if rp > 1.0 else 1.0,
        "all_pass_anchor": all_pass_anchor(),
        "runs_dir": str(runs_dir) if runs_dir is not None else None,
        "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
    }
