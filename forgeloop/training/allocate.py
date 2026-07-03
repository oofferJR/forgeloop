"""ADAPTIVE TEST-TIME COMPUTE ALLOCATION — spend more real executions on the frontier-hard tasks.

**reward = reality, and the allocator NEVER touches it.** This module decides only ONE thing:
HOW MANY candidate patches each task should have executed by the REAL verifier. Every one of those
executions is still scored by the real toolchain (via `select.best_of_n_execution` -> the real
`score_completion`); no model ever decides pass/fail, and no model decides the allocation either.
The split of a fixed sampling budget across tasks is pure arithmetic over EXECUTED pass-rates.

The idea (Snell 2408.03314, "Scaling LLM Test-Time Compute Optimally"): the optimal number of
samples to spend on a task depends on its DIFFICULTY. A saturated task (the policy already solves it
every time) or a dead task (never solves it) gains almost nothing from more samples; a frontier task
that the policy solves *sometimes* is exactly where an extra sample most often flips a run from fail
to pass. So:

  1. PROBE round: run `n0` real executions on every task and measure its empirical pass-rate `rho`
     (fraction of the n0 probe candidates the real verifier passed).
  2. DIFFICULTY-WEIGHT the REMAINING budget by `curriculum.frontier_weight(rho)` = 4*rho*(1-rho),
     the Bernoulli-variance bump: 0 at rho=0 and rho=1, peaks at rho=0.5. A task the policy solves
     ~half the time is the most informative place to spend the marginal sample. (Optionally grant
     already-solved / dead tasks a small floor so they still get probed — off by default.)
  3. Hand back {task_id -> total n_samples} (>= n0 each, sum <= total_budget). A saturated task keeps
     just its probe samples; the frontier soaks up the rest.

This mirrors successive-halving / difficulty-dependent allocation without ever letting a model into
the loop: the ONLY inputs are executed pass-rates, and the ONLY output is an integer sample count the
real verifier will honor.

PURE stdlib (only `math`) at module load. `run_allocated_bench` imports the (also-pure) bench/reward
orchestration lazily, so importing this module drags in NO torch/numpy. Default bench path (allocate
off) is untouched — this is an ADDITIVE, separate entry point.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

# frontier_weight = 4*rho*(1-rho) with an optional dead floor — reused verbatim (reward = reality).
from forgeloop.training.curriculum import frontier_weight


def _clamp_int(x, lo: int) -> int:
    xi = int(x)
    return lo if xi < lo else xi


def allocate_budget(per_task_passrates: dict, total_budget: int, n0: int = 2,
                    dead_floor: float = 0.0, min_per_task: Optional[int] = None,
                    max_per_task: Optional[int] = None) -> dict:
    """Split a fixed sampling budget across tasks by EXECUTED difficulty. Pure arithmetic.

    Args:
      per_task_passrates: {task_id -> rho} where rho in [0, 1] is the task's empirical pass-rate
                          measured over its probe round (fraction of n0 probe candidates the REAL
                          verifier passed). This is the ONLY signal — no model.
      total_budget:       total number of real executions to distribute across ALL tasks. Includes
                          the probe samples already spent (n0 per task). Clamped so every task gets
                          at least its probe count.
      n0:                 probe samples per task (the floor every task keeps). >= 1.
      dead_floor:         optional frontier_weight floor for dead (rho==0) tasks so they still draw
                          a sliver of extra budget for exploration (default 0.0 = don't).
      min_per_task:       optional hard floor on the returned count per task (default = n0).
      max_per_task:       optional hard ceiling on the returned count per task (default = no cap).

    Returns:
      {task_id -> n_samples}: an integer >= n0 (and >= min_per_task) for every task, with
      sum(values) <= total_budget. A task's share of the REMAINING budget (total_budget - n0*T) is
      proportional to frontier_weight(rho); tasks with weight 0 (saturated, and dead unless
      dead_floor>0) keep exactly their probe floor. Empty input -> {}.

    Invariants (tested):
      * a frontier task (rho ~ 0.5) receives strictly MORE than a saturated (rho==1) or dead (rho==0)
        task, given spare budget;
      * every task gets >= n0 samples (nothing is starved below its probe);
      * total spent <= total_budget WHENEVER the budget can cover the probe floors
        (total_budget >= n0*T). If total_budget < n0*T the caller under-budgeted below what it has
        ALREADY probed, so every task is still handed its honest n0 probe count and the sum equals
        n0*T > total_budget — that overspend is the probe cost the caller already paid, never
        force-fed extra. A caller-supplied `min_per_task` is clamped so it can NEVER push the sum
        above the budget on its own: it is capped at total_budget//T (but never below n0), so the
        floors fit whenever n0*T <= total_budget.
      * degenerate all-saturated / all-dead -> everyone gets the floor, no spare is force-fed.
    """
    tasks = list(per_task_passrates.keys())
    if not tasks:
        return {}

    n0 = _clamp_int(n0, 1)
    total_budget = int(total_budget)

    T = len(tasks)
    floor = n0
    if min_per_task is not None:
        # A user-supplied floor may exceed n0, but must NOT be allowed to overspend the budget by
        # itself: cap it at what the budget affords per task (total_budget // T), yet never drop it
        # below the probe count n0 (that count was already spent — honest, not force-fed). So when
        # the budget covers the probes (n0*T <= total_budget) the floors are guaranteed to fit.
        req = _clamp_int(min_per_task, 1)
        affordable = total_budget // T if T > 0 else req
        floor = max(n0, min(req, max(affordable, n0)))

    # Baseline: everyone keeps their probe floor. If the budget can't even cover the probe floors
    # (total_budget < n0*T), hand back n0 for each (the caller can't spend fewer than it probed) —
    # sum may exceed a too-small budget only because probing already happened; that's honest, not
    # force-fed extra. `min_per_task` never contributes to that overspend (it was clamped above).
    alloc = {t: floor for t in tasks}
    spare = total_budget - floor * T
    if spare <= 0:
        if max_per_task is not None:
            cap = _clamp_int(max_per_task, floor)
            alloc = {t: min(n, cap) for t, n in alloc.items()}
        return alloc

    # Difficulty weights from EXECUTED pass-rates. frontier_weight is 0 at rho in {0,1} (unless a
    # dead_floor lifts rho==0), peaks at 0.5. This is the whole allocation policy.
    weights = {t: frontier_weight(per_task_passrates[t], dead_floor=dead_floor) for t in tasks}
    total_w = math.fsum(weights.values())
    if total_w <= 0.0:
        # All tasks saturated/dead (no learnable frontier) -> no informative place to spend the
        # spare. Leave everyone at the floor rather than force-feeding uninformative samples.
        if max_per_task is not None:
            cap = _clamp_int(max_per_task, floor)
            alloc = {t: min(n, cap) for t, n in alloc.items()}
        return alloc

    # Proportional integer split of `spare` by weight (largest-remainder / Hamilton method so the
    # handed-out extras sum to EXACTLY spare and never exceed total_budget).
    exact = {t: spare * (weights[t] / total_w) for t in tasks}
    extra = {t: int(math.floor(exact[t])) for t in tasks}
    handed = sum(extra.values())
    remainder = spare - handed  # 0..T-1 leftover units from flooring
    # Give the leftover units to the tasks with the largest fractional parts (ties -> heavier weight,
    # then stable task order) so the most-informative tasks win the rounding.
    order = sorted(
        tasks,
        key=lambda t: (exact[t] - math.floor(exact[t]), weights[t]),
        reverse=True,
    )
    for t in order[:remainder]:
        extra[t] += 1

    for t in tasks:
        alloc[t] = floor + extra[t]

    if max_per_task is not None:
        cap = _clamp_int(max_per_task, floor)
        alloc = {t: min(n, cap) for t, n in alloc.items()}

    return alloc


# --- End-to-end driver: probe -> allocate -> spend, all through the REAL verifier -----------------


def _score_n_candidates(task, sandbox, candidates: list, weights=None) -> dict:
    """Run `candidates` through the REAL verifier via select.best_of_n_execution and summarize.

    Returns {solved: bool, n_samples: int, best_reward: float, any_passed: bool, pass_rate: float}.
    solved == any candidate the real verifier passed. No model — best_of_n_execution applies each
    patch and runs the real toolchain, resetting the sandbox afterward."""
    from forgeloop.training.select import best_of_n_execution

    if not candidates:
        return {"solved": False, "n_samples": 0, "best_reward": 0.0,
                "any_passed": False, "pass_rate": 0.0}
    best_index, best_result, all_results = best_of_n_execution(task, sandbox, candidates, weights)
    n_pass = sum(1 for r in all_results if getattr(r, "passed", False))
    return {
        "solved": bool(best_result.passed),
        "n_samples": len(candidates),
        "best_reward": float(best_result.total),
        "any_passed": n_pass > 0,
        "pass_rate": n_pass / len(candidates),
    }


def run_allocated_bench(task_files, candidate_provider, models_cfg: Optional[Path] = None,
                        total_budget: int = 0, n0: int = 2, dead_floor: float = 0.0,
                        max_per_task: Optional[int] = None, weights=None,
                        skip_fixed_k_comparison: bool = False,
                        run_dir_root: Optional[Path] = None, log=print) -> dict:
    """Adaptive-allocation bench: probe every task with n0 real executions, allocate the REMAINING
    budget toward the frontier, spend it, and report solved + samples_spent per task, plus a
    budget-vs-fixed-k comparison. Every execution is scored by the REAL verifier (export=False —
    nothing is harvested, exactly like `bench.run_bench`).

    COST NOTE (honest accounting): `total_budget` governs the ADAPTIVE spend (probe + allocated
    extras); `samples_spent_total` counts exactly that and is <= total_budget. By default this ALSO
    runs a uniform fixed-k baseline (k = total_budget // T per task) at the SAME nominal budget for a
    head-to-head comparison, so the TOTAL real executions performed are roughly
    `samples_spent_total + comparison.fixed_k.samples` (~2x total_budget). Every one of those extra
    executions is still judged by the real verifier (no fake verdicts) — but a caller budgeting
    compute should expect the baseline's cost on top. Pass `skip_fixed_k_comparison=True` to run ONLY
    the adaptive spend (then comparison.fixed_k is reported with samples=0, solved=None, skipped=True).

    `candidate_provider(task, n)` -> list[str] of up to n candidate completion strings (patch JSON)
    for the given task. This is the ONLY injection point: the caller supplies candidate patches (a
    real diverse LLM, a MockProvider, or a synthetic list for offline tests). The allocator and the
    verifier are model-free.

    Args:
      task_files:        iterable of task YAML paths.
      candidate_provider: callable (task, n_wanted) -> list[str] candidate completions.
      models_cfg:        unused today (kept for signature symmetry with run_bench; candidates come
                         from `candidate_provider`). Accepted so a caller can thread config through.
      total_budget:      total real executions across ALL tasks (probe + adaptive). If 0 or < n0*T
                         it is raised to n0*T (probe-only) so every task is at least probed.
      n0:                probe executions per task (>= 1).
      dead_floor:        exploration floor for dead tasks in the allocation (default 0.0).
      max_per_task:      optional ceiling on executions per task.
      weights:           optional RewardWeights forwarded to the real scorer.
      skip_fixed_k_comparison: if True, run ONLY the adaptive spend and skip the uniform fixed-k
                         baseline (halves the total real executions). Default False (baseline runs,
                         ~2x cost — see COST NOTE). When skipped, comparison.fixed_k is
                         {k, samples: 0, solved: None, skipped: True}.
      run_dir_root:      parent dir for per-task sandboxes (default: a temp dir).
      log:               line logger.

    Returns a json-serializable dict:
      {
        "tasks": [{task_id, pass_rate_probe, weight, allocated, samples_spent, solved,
                   solved_in_probe, best_reward}, ...],
        "n0": int, "total_budget": int, "allocated": {task_id -> n}, "solved_total": int,
        "samples_spent_total": int, "total": int,
        "comparison": {"fixed_k": {"k", "samples", "solved", "skipped"},
                       "allocated": {"samples", "solved"}}   # same total spend, adaptive vs uniform
      }
    """
    import tempfile

    from forgeloop.runtime.sandbox import make_sandbox
    from forgeloop.schemas.task import Task

    n0 = _clamp_int(n0, 1)
    task_list = list(task_files)
    T = len(task_list)
    if T == 0:
        return {"tasks": [], "n0": n0, "total_budget": int(total_budget), "allocated": {},
                "solved_total": 0, "samples_spent_total": 0, "total": 0,
                "comparison": {"fixed_k": {"k": 0, "samples": 0, "solved": 0, "skipped": False},
                               "allocated": {"samples": 0, "solved": 0}}}

    # Ensure the budget at least covers a probe round for every task.
    total_budget = max(int(total_budget), n0 * T)

    if run_dir_root is None:
        run_dir_root = Path(tempfile.mkdtemp(prefix="forgeloop-allocate-"))
    else:
        run_dir_root = Path(run_dir_root)
        run_dir_root.mkdir(parents=True, exist_ok=True)

    # Load tasks once; key everything by task_id (fall back to index for id-less tasks). Each entry
    # may be a YAML path (like bench.run_bench) OR an already-constructed Task (offline callers /
    # tests build tasks in memory) — accept both.
    tasks: dict[str, Task] = {}
    order: list[str] = []
    for i, tf in enumerate(task_list):
        task = tf if isinstance(tf, Task) else Task.from_yaml(tf)
        tid = getattr(task, "task_id", None) or f"task-{i}"
        # Disambiguate duplicate ids so nothing is silently overwritten.
        if tid in tasks:
            tid = f"{tid}-{i}"
        tasks[tid] = task
        order.append(tid)

    # --- PROBE round: n0 real executions per task -> empirical pass-rate rho -----------------------
    probe: dict[str, dict] = {}
    passrates: dict[str, float] = {}
    for tid in order:
        task = tasks[tid]
        sandbox = make_sandbox(task, run_dir_root / tid / "probe")
        try:
            sandbox.prepare()
            cands = list(candidate_provider(task, n0))[:n0]
            summary = _score_n_candidates(task, sandbox, cands, weights)
        finally:
            sandbox.cleanup()
        probe[tid] = summary
        passrates[tid] = summary["pass_rate"]
        log(f"  probe {tid}: {summary['n_samples']} sample(s), "
            f"pass_rate={summary['pass_rate']:.2f}, solved={summary['solved']}")

    # --- ALLOCATE the remaining budget by executed difficulty -------------------------------------
    allocated = allocate_budget(passrates, total_budget, n0=n0, dead_floor=dead_floor,
                                max_per_task=max_per_task)

    # --- SPEND: for each task, if it earned MORE than its probe count, run the extra executions. ---
    # A task already solved in the probe still gets its allocated extras run (the allocator, not the
    # verifier, decides count) but extras beyond n0 are only requested when allocated > n0.
    rows = []
    solved_total = 0
    samples_spent_total = 0
    for tid in order:
        task = tasks[tid]
        n_alloc = int(allocated.get(tid, n0))
        p = probe[tid]
        solved = bool(p["solved"])
        best_reward = float(p["best_reward"])
        spent = int(p["n_samples"])

        extra = n_alloc - spent
        if extra > 0 and not solved:
            # Spend the adaptive extras only when the probe didn't already solve it (no point
            # re-executing a solved task — reality already said pass). Fresh sandbox, real verifier.
            sandbox = make_sandbox(task, run_dir_root / tid / "extra")
            try:
                sandbox.prepare()
                more = list(candidate_provider(task, extra))[:extra]
                summary = _score_n_candidates(task, sandbox, more, weights)
            finally:
                sandbox.cleanup()
            spent += summary["n_samples"]
            solved = solved or summary["solved"]
            best_reward = max(best_reward, summary["best_reward"])

        solved_total += 1 if solved else 0
        samples_spent_total += spent
        rows.append({
            "task_id": tid,
            "pass_rate_probe": round(passrates[tid], 4),
            "weight": round(frontier_weight(passrates[tid], dead_floor=dead_floor), 6),
            "allocated": n_alloc,
            "samples_spent": spent,
            "solved": solved,
            "solved_in_probe": bool(p["solved"]),
            "best_reward": round(best_reward, 6),
        })
        log(f"  spend {tid}: allocated={n_alloc} spent={spent} solved={solved}")

    # --- Fixed-k comparison at the SAME total budget: uniform k = total_budget // T per task. ------
    # OFF-SWITCH: skip_fixed_k_comparison runs ONLY the adaptive spend (no second baseline pool), so
    # total real executions == samples_spent_total. By default the baseline DOES run (honest ~2x cost
    # — see COST NOTE); its fixed_k.samples make that extra spend explicit in the report.
    fixed_k = max(1, total_budget // T)
    if skip_fixed_k_comparison:
        fixed_block = {"k": fixed_k, "samples": 0, "solved": None, "skipped": True}
    else:
        fixed_solved = 0
        fixed_samples = 0
        for tid in order:
            task = tasks[tid]
            sandbox = make_sandbox(task, run_dir_root / tid / "fixedk")
            try:
                sandbox.prepare()
                cands = list(candidate_provider(task, fixed_k))[:fixed_k]
                summary = _score_n_candidates(task, sandbox, cands, weights)
            finally:
                sandbox.cleanup()
            fixed_samples += summary["n_samples"]
            fixed_solved += 1 if summary["solved"] else 0
        fixed_block = {"k": fixed_k, "samples": fixed_samples, "solved": fixed_solved,
                       "skipped": False}

    return {
        "tasks": rows,
        "n0": n0,
        "total_budget": total_budget,
        "allocated": allocated,
        "solved_total": solved_total,
        "samples_spent_total": samples_spent_total,
        "total": T,
        "comparison": {
            "fixed_k": fixed_block,
            "allocated": {"samples": samples_spent_total, "solved": solved_total},
        },
    }
