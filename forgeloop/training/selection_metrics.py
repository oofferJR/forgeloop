"""Selection-lift metrics — does a selector EARN its sample cost? (Bench measurement, PURE stdlib.)

**reward = reality.** Every verdict this module consumes is a REAL executed pass/fail from the
disposable sandbox verifier; NO model ever decides pass/fail here. This module only does arithmetic
over per-candidate executed verdicts — it is the honest scoreboard that keeps every test-time-compute
selector honest.

The measurement it implements (the matched-budget selection audit):

  * Snell 2408.03314 — "scaling test-time compute" only pays if the *selection* mechanism actually
    converts extra samples into extra solved tasks AT EQUAL BUDGET. A selector that spends N executions
    but does no better than the first sample (pass@1) has not earned its cost.
  * Large Language Monkeys / CodeMonkeys 2501.14723 — the coverage-vs-selection gap: `oracle` (ANY of
    the N candidates solved) is the SELECTOR-AGNOSTIC upper bound (perfect selection). The gap between
    what the selector actually recovered and that oracle is exactly how much selection is leaving on the
    table. selection_efficiency normalizes that recovery into [0, 1].

Per task we are given the N candidates' REAL executed verdicts (a list of bools) and the index the
selector picked (which is ALSO re-executed for real — its verdict is `verdicts[selected_index]`). From
those three numbers, per task:

  * pass_at_1        = verdicts[0]                    (the honest single-shot number: first candidate)
  * oracle           = any(verdicts)                  (perfect selection — the upper bound)
  * selector_solved  = verdicts[selected_index]       (what the selector actually recovered)
  * sample_cost      = N                              (real executions spent)

Aggregated over a task set:

  * pass_at_1_rate / oracle_rate / selector_rate      (fractions of tasks solved)
  * selection_efficiency = (selector_rate - pass_at_1_rate) / (oracle_rate - pass_at_1_rate)
        -> 1.0 == selector recovered the FULL oracle headroom; 0.0 == no better than pass@1;
           None ("n/a") when oracle_rate == pass_at_1_rate (no headroom -> undefined, guarded).
  * earns_cost = selector_rate > pass_at_1_rate       (did paying for N samples beat the free first one?)

PURE stdlib (no imports beyond typing). Loads + tests with zero ML deps. Consumed by the selection-lift
bench harness (forgeloop/bench_select.py) and importable anywhere the raw verdicts already exist.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence


def _as_bools(verdicts: Iterable) -> List[bool]:
    """Coerce an iterable of executed verdicts into a plain list[bool] (defensive, total)."""
    return [bool(v) for v in verdicts]


def per_task_record(verdicts: Sequence, selected_index: int,
                    task_id: Optional[str] = None) -> dict:
    """Build one task's selection record from its candidates' REAL executed verdicts.

    Args:
      verdicts:       the N candidates' executed pass/fail bools, in sample order. verdicts[0] is the
                      FIRST sample (the pass@1 candidate). Every entry is a real verifier verdict.
      selected_index: the index (into `verdicts`) the selector chose. The selector's own verdict is
                      `verdicts[selected_index]` — reality always re-executes the pick, so this is a
                      real executed outcome too, never a model's opinion. A negative / out-of-range
                      index (selector abstained / nothing parsed) counts as NOT solved by the selector.
      task_id:        optional label carried through into aggregate reporting.

    Returns a json-serializable dict:
      {task_id, n_candidates, pass_at_1, oracle, selector_solved, selected_index, sample_cost}
    """
    v = _as_bools(verdicts)
    n = len(v)
    pass_at_1 = bool(v[0]) if n else False
    oracle = any(v)
    if 0 <= int(selected_index) < n:
        selector_solved = bool(v[int(selected_index)])
    else:
        # Out-of-range / abstain: the selector produced no valid pick -> it solved nothing.
        selector_solved = False
    return {
        "task_id": task_id,
        "n_candidates": n,
        "pass_at_1": pass_at_1,
        "oracle": oracle,
        "selector_solved": selector_solved,
        "selected_index": int(selected_index),
        "sample_cost": n,  # N real executions spent to produce+judge the candidates
    }


def selection_efficiency(selector_rate: float, pass_at_1_rate: float,
                         oracle_rate: float) -> Optional[float]:
    """Fraction of the selector-agnostic headroom (oracle over pass@1) the selector recovered.

        (selector_rate - pass_at_1_rate) / (oracle_rate - pass_at_1_rate)

    1.0 == recovered the FULL oracle headroom (selection is as good as perfect); 0.0 == exactly pass@1
    (extra samples bought nothing); negative == the selector did WORSE than just taking the first
    sample (an actively harmful selector).

    Zero-denominator guard: when `oracle_rate == pass_at_1_rate` there is NO headroom for any selector
    to recover (the first sample already matches the oracle on every task, or nothing is solvable), so
    the ratio is undefined -> returns None. Callers render None as the string "n/a"."""
    denom = oracle_rate - pass_at_1_rate
    if denom == 0.0:
        return None  # no headroom -> efficiency undefined (guarded division by zero)
    return (selector_rate - pass_at_1_rate) / denom


def aggregate_selection_report(per_task_records: Iterable) -> dict:
    """Roll per-task selection records up into the matched-budget selection-lift report.

    Each record is a dict as produced by `per_task_record` (only the keys `pass_at_1`, `oracle`,
    `selector_solved`, `sample_cost` are required; extras like `task_id` are carried through). No
    model is consulted — this is pure arithmetic over executed verdicts.

    Returns a json-serializable dict:
      {
        total, pass_at_1_rate, oracle_rate, selector_rate,
        selection_efficiency,      # float in (-inf, 1], or None when oracle==pass@1 (undefined)
        selection_efficiency_str,  # the same value rendered ("n/a" when None) for a human summary line
        earns_cost,                # bool: selector_rate > pass_at_1_rate (beat the free first sample)
        total_sample_cost, avg_sample_cost,  # real executions spent (N summed / averaged over tasks)
        headroom,                  # oracle_rate - pass_at_1_rate (the selectable gap; 0 => nothing to earn)
        tasks,                     # the per-task records, unchanged (audit trail)
      }
    An empty task set yields all-zero rates, efficiency None ("n/a"), earns_cost False.
    """
    records = list(per_task_records)
    total = len(records)

    if total == 0:
        return {
            "total": 0,
            "pass_at_1_rate": 0.0,
            "oracle_rate": 0.0,
            "selector_rate": 0.0,
            "selection_efficiency": None,
            "selection_efficiency_str": "n/a",
            "earns_cost": False,
            "total_sample_cost": 0,
            "avg_sample_cost": 0.0,
            "headroom": 0.0,
            "tasks": [],
        }

    n_pass_at_1 = sum(1 for r in records if r.get("pass_at_1"))
    n_oracle = sum(1 for r in records if r.get("oracle"))
    n_selector = sum(1 for r in records if r.get("selector_solved"))
    total_cost = sum(int(r.get("sample_cost", 0) or 0) for r in records)

    pass_at_1_rate = n_pass_at_1 / total
    oracle_rate = n_oracle / total
    selector_rate = n_selector / total

    eff = selection_efficiency(selector_rate, pass_at_1_rate, oracle_rate)
    # A selector EARNS its cost iff it strictly beats the free first sample at equal budget.
    earns_cost = selector_rate > pass_at_1_rate

    return {
        "total": total,
        "pass_at_1_rate": round(pass_at_1_rate, 6),
        "oracle_rate": round(oracle_rate, 6),
        "selector_rate": round(selector_rate, 6),
        "selection_efficiency": (round(eff, 6) if eff is not None else None),
        "selection_efficiency_str": ("n/a" if eff is None else f"{eff:.4f}"),
        "earns_cost": bool(earns_cost),
        "total_sample_cost": total_cost,
        "avg_sample_cost": round(total_cost / total, 6),
        "headroom": round(oracle_rate - pass_at_1_rate, 6),
        "tasks": records,
    }
