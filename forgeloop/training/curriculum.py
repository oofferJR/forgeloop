"""Frontier curriculum — turn REAL bench pass@k numbers into a learnable-frontier sampling schedule.

**reward = reality, and so is the curriculum.** This module never asks a model where the learning
signal is; it reads the empirical per-task pass-rate straight off `forgeloop.bench.run_bench`'s report
(the fraction of k independent real-verifier runs that actually solved each task) and buckets tasks by
where an RL update can still move the needle.

The heuristic (a well-motivated zone-of-proximal-development / learnable-frontier weighting, NOT an
over-claimed paper result):

  * DEAD      (empirical pass-rate == 0): the policy never solves it under the real verifier. Every
              sampled group is all-fail, so the GRPO relative advantage is ~0 — no gradient. Sampling
              it burns compute for little learning signal.
  * SATURATED (pass-rate == 1): the policy always solves it. Every group is all-pass, advantage ~0
              again — nothing left to learn here either.
  * FRONTIER  (0 < pass-rate < 1): the policy sometimes solves it. A sampled GRPO group is a MIX of
              passes and fails, which is exactly where the relative-advantage signal is richest — the
              model gets pulled toward the completions that actually passed. This is the frontier.

So we weight tasks by how close their empirical pass-rate is to the middle. The canonical
informativeness shape is the Bernoulli-variance bump `4*rho*(1-rho)`: it is 0 at rho=0 and rho=1 and
peaks at rho=0.5 (=1.0), mirroring how a GRPO group's within-group reward variance — the thing that
actually produces a non-zero advantage — peaks when the group is a 50/50 mix. `dead_floor` optionally
grants dead tasks a small exploration weight (default 0: don't spend on them).

The output is a plain json-serializable schedule a GRPO driver can sample task YAMLs from
(weights sum to 1 when `normalize`). Everything here is grounded in executed pass@k numbers.

PURE stdlib (only `json`, `math`, `pathlib`). Loads + tests with ZERO ML deps — no torch, no numpy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

DEAD = "dead"
FRONTIER = "frontier"
SATURATED = "saturated"


def task_pass_rate(task_record: dict, k: Optional[int] = None) -> float:
    """Empirical pass-rate for one bench task record, in [0, 1].

    The honest signal is `#runs that solved / #runs`, computed from the per-run `runs` list that
    `run_bench` attaches to every task (`runs=[{solved: bool, ...}, ...]`). When `runs` is present we
    ignore `k` and divide by the actual number of runs observed (robust to a run that errored out
    without appending a record). If `runs` is absent or empty we fall back to the coarse booleans
    `run_bench` also reports: `solved_any` (then `solved_first`) -> 1.0 if solved else 0.0. The result
    is clamped to [0, 1].

    `k` is accepted for API symmetry / callers that want to pass the report's k, but the run-derived
    path does not need it (len(runs) is authoritative)."""
    runs = task_record.get("runs")
    if runs:
        n = len(runs)
        if n > 0:
            solved = sum(1 for r in runs if r.get("solved"))
            rate = solved / n
            return 0.0 if rate < 0.0 else (1.0 if rate > 1.0 else rate)

    # Fallback: no per-run vector -> use the coarse booleans (a single-shot 1.0/0.0 estimate).
    for key in ("solved_any", "solved_first"):
        if key in task_record:
            return 1.0 if task_record.get(key) else 0.0
    return 0.0


def _bucket_of(rate: float) -> str:
    """Bucket a single pass-rate. Boundaries are EXCLUSIVE for frontier: rate==0 is dead, rate==1 is
    saturated, and frontier is the OPEN interval (0, 1). Comparisons are EXACT (rate <= 0.0 / rate
    >= 1.0), no epsilon: a pass-rate is #solved/#runs, so a genuinely-saturated task divides to
    exactly 1.0 and a task solved on all-but-one run lands strictly inside (0, 1) as intended.
    frontier_weight uses the same exact endpoints, so bucket and weight always agree."""
    if rate <= 0.0:
        return DEAD
    if rate >= 1.0:
        return SATURATED
    return FRONTIER


def bucket_tasks(report: dict, k: Optional[int] = None) -> dict:
    """Partition a bench report's tasks into {dead, frontier, saturated} lists of task_ids.

    Boundary treatment (explicit, tested): pass-rate == 0 -> dead; == 1 -> saturated; strictly
    between -> frontier. A task with no `task_id` is keyed by its list index so nothing is dropped.
    `k` defaults to the report's own `k` (passed through to `task_pass_rate`, which prefers the
    per-run count anyway)."""
    if k is None:
        k = report.get("k")
    buckets: dict[str, list] = {DEAD: [], FRONTIER: [], SATURATED: []}
    for i, t in enumerate(report.get("tasks", [])):
        tid = t.get("task_id", f"task-{i}")
        rate = task_pass_rate(t, k)
        buckets[_bucket_of(rate)].append(tid)
    return buckets


def frontier_weight(rate: float, dead_floor: float = 0.0) -> float:
    """Un-normalized informativeness weight for a task at empirical pass-rate `rate` in [0, 1].

    Shape (the whole point):
      * rate == 1 (SATURATED)      -> 0.0   (always solved; nothing to learn)
      * rate == 0 (DEAD)           -> dead_floor  (default 0.0; a small optional exploration weight)
      * 0 < rate < 1 (FRONTIER)    -> 4 * rate * (1 - rate), the Bernoulli-variance bump.

    The interior curve is 0 at the endpoints and peaks at rate=0.5 (value 1.0), so a task the policy
    solves ~half the time carries the most weight — that's where a GRPO group is the most mixed and
    the relative-advantage signal is richest. `dead_floor` lets you optionally spend a little sampling
    budget probing tasks currently at 0 (exploration); it applies ONLY at rate==0, never at rate==1
    (a saturated task is genuinely done). Clamps `rate` to [0, 1] and forbids a negative floor."""
    r = 0.0 if rate < 0.0 else (1.0 if rate > 1.0 else float(rate))
    if dead_floor < 0.0:
        dead_floor = 0.0
    if r >= 1.0:
        return 0.0
    if r <= 0.0:
        return dead_floor
    return 4.0 * r * (1.0 - r)


def frontier_schedule(report: dict, dead_floor: float = 0.0, normalize: bool = True,
                      k: Optional[int] = None) -> dict:
    """Build a frontier-weighted sampling schedule from a bench report.

    Returns a json-serializable dict::

        {
          "buckets":  {"dead": [...], "frontier": [...], "saturated": [...]},   # task_ids
          "schedule": [{"task_id", "pass_rate", "bucket", "weight"}, ...],       # per task, ordered
          "totals":   {"dead": int, "frontier": int, "saturated": int},         # bucket sizes
          "k":        <report k>,
          "dead_floor": <float>,
          "normalized": <bool>,
        }

    When `normalize` (default) the `weight` field across the schedule sums to 1.0 (a sampling
    distribution) — as long as at least one task carries positive weight; if every weight is 0 (e.g.
    all tasks dead with dead_floor=0, or all saturated) weights are left at 0 and `normalized` is
    reported False, so a caller can detect "nothing learnable here" instead of dividing by zero.

    Invariant (tested): every FRONTIER task carries STRICTLY MORE weight than any dead or saturated
    task. Saturated tasks always have weight 0; dead tasks have weight `dead_floor`, which callers
    keep below the minimum interior weight (the interior bump is 0 only in the limit, so any real
    frontier task with a computed pass-rate strictly inside (0,1) has weight > 0)."""
    if k is None:
        k = report.get("k")
    if dead_floor < 0.0:
        dead_floor = 0.0

    rows = []
    for i, t in enumerate(report.get("tasks", [])):
        tid = t.get("task_id", f"task-{i}")
        rate = task_pass_rate(t, k)
        rows.append({
            "task_id": tid,
            "pass_rate": round(rate, 6),
            "bucket": _bucket_of(rate),
            "weight": frontier_weight(rate, dead_floor=dead_floor),
        })

    normalized = False
    if normalize:
        total = math.fsum(r["weight"] for r in rows)
        if total > 0.0:
            for r in rows:
                r["weight"] = r["weight"] / total
            normalized = True

    # Round weights AFTER normalization for a clean, stable JSON payload.
    for r in rows:
        r["weight"] = round(r["weight"], 8)

    buckets = {DEAD: [], FRONTIER: [], SATURATED: []}
    for r in rows:
        buckets[r["bucket"]].append(r["task_id"])

    return {
        "buckets": buckets,
        "schedule": rows,
        "totals": {DEAD: len(buckets[DEAD]),
                   FRONTIER: len(buckets[FRONTIER]),
                   SATURATED: len(buckets[SATURATED])},
        "k": k,
        "dead_floor": dead_floor,
        "normalized": normalized,
    }


def write_schedule(report: dict, out_path, dead_floor: float = 0.0, normalize: bool = True,
                   k: Optional[int] = None) -> dict:
    """Compute `frontier_schedule` AND write it as pretty JSON to `out_path`. Returns the dict.

    The written file is exactly the returned schedule (indent=2), so it round-trips through
    `json.load`. Parent directories are created as needed."""
    schedule = frontier_schedule(report, dead_floor=dead_floor, normalize=normalize, k=k)
    out = Path(out_path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    return schedule
