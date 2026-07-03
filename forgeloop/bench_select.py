"""BENCH SELECTION-LIFT axis — measure whether a selector EARNS its sample cost (reward = reality).

This is the measurement harness that keeps every test-time-compute selection pick HONEST. For each
task it samples N candidate patches, runs the REAL verifier on EVERY candidate (so we know each one's
true executed pass/fail), records the index a chosen `select_mode` would pick, and rolls the whole set
up into the matched-budget selection-lift report (forgeloop/training/selection_metrics.py):

  pass@1 (first sample)  vs  selector (the pick, RE-EXECUTED)  vs  oracle (ANY candidate solved).

A selector that spends N real executions but does not beat pass@1 at equal budget is flagged
`earns_cost=False` — no matter how it ranks. NO model ever decides pass/fail here: the winner is the
real verifier's verdict on the selected candidate, and the "consensus" a selector forms is over the
EXECUTED per-check signature, never a model's opinion. (Snell 2408.03314 matched-budget eval;
CodeMonkeys / Large Language Monkeys 2501.14723 coverage-vs-selection gap.)

Design constraints (mirror bench.py):
  * NEVER exports to the dataset. It scores candidates with `training.reward.score_completion` through a
    disposable sandbox (`TaskReward`) — it does NOT call `run_task`, so `dataset/{sft,dpo,repair}.jsonl`
    is never touched. Pure measurement.
  * PURE ORCHESTRATION. No torch at module load: `reward`/`select`/`selection_metrics` are all pure
    stdlib-level orchestration; the ORM path (VerifierScorer) is only imported lazily by select.py when
    a select_mode actually needs it, so the default execution/signature axes never drag torch in.
  * OFFLINE-friendly. A provider is injected (MockProvider / any scripted provider) so the SELECTION
    LOGIC is exercised with controlled candidates against a REAL LocalSandbox — a diverse real LLM is
    not needed to prove the selector earns (or fails to earn) its cost.

The rollup goes straight into `forgeloop bench --selection-axis N`'s JSON out + a human summary line.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

from forgeloop.agents.coder import PatchParseError, parse_files_response
from forgeloop.agents.context import build_context
from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
from forgeloop.schemas.task import Task
from forgeloop.training import selection_metrics
from forgeloop.training.reward import RewardWeights, TaskReward
from forgeloop.training.select import (best_of_n_execution, best_of_n_signature,
                                       sample_candidates)


def _select_index(select_mode: str, task, sandbox, parsed_texts: Sequence[str],
                  weights: Optional[RewardWeights], all_results, log=None) -> int:
    """Return the index the given select_mode would pick over ALREADY-PARSED candidate texts.

    Every branch is grounded in REAL execution:
      * "execution" (default): the reward-ranked winner of best_of_n_execution — reuses `all_results`
        (already computed by the caller) so the verifier is not re-run for the default axis.
      * "signature": cluster on the frozen EXECUTED per-check signature and pick from the largest
        all-passed cluster (best_of_n_signature). Falls back to reward-ranked execution when NO cluster
        is all-passed (never fakes a green pick). No ORM here — the model-grounded tie-break is out of
        scope for an offline, torch-free selection audit.
    A negative index means the selector abstained (nothing safe to pick); selection_metrics scores that
    as "selector solved nothing", which is the honest reading."""
    mode = (select_mode or "execution").lower()
    if mode == "signature":
        win, _report = best_of_n_signature(task, sandbox, list(parsed_texts), weights)
        if win < 0:
            # No all-passed cluster -> fall back to reward-ranked execution (mirrors produce_best_of_n).
            bi = _best_index_from_results(all_results)
            if log:
                log("    selection-axis[signature]: no all-passed cluster -> execution fallback")
            return bi
        return win
    # default: execution — reward-ranked winner over the real verifier verdicts we already have.
    return _best_index_from_results(all_results)


def _best_index_from_results(all_results) -> int:
    """Reward-ranked winner over already-executed RewardResults (a passing candidate beats any failing
    one; ties break on total reward, then lowest index). Mirrors best_of_n_execution's ranking key so
    the default axis needs no re-execution. Returns -1 for an empty list."""
    best_index = -1
    best_key = None
    for i, r in enumerate(all_results):
        key = (1 if r.passed else 0, r.total)
        if best_key is None or key > best_key:
            best_key = key
            best_index = i
    return best_index


def run_selection_bench(task_files: Sequence, models_cfg: Optional[Path] = None, n: int = 4,
                        select_mode: str = "execution", provider=None,
                        provider_factory: Optional[Callable] = None,
                        weights: Optional[RewardWeights] = None,
                        run_dir_root: Optional[Path] = None, log=print) -> dict:
    """Measure selection lift over `task_files`: sample N candidates per task, judge EACH with the real
    verifier, record the `select_mode` pick, and roll up the matched-budget selection-lift report.

    Args:
      task_files:       iterable of task YAML paths (or Task objects).
      models_cfg:       kept for signature symmetry with run_bench; unused when a provider is injected.
      n:                candidates sampled per task (the real-execution budget; >=1).
      select_mode:      "execution" (default) | "signature" — which selector's pick to audit. Both go
                        through the real verifier; no model decides pass/fail.
      provider:         an injected LLM provider (e.g. MockProvider) sampled `n` times per task. When
                        None, `provider_factory(task)` is called to build one per task (offline scripted
                        providers can then vary their candidate list per task).
      provider_factory: optional `task -> provider` builder used when `provider` is None.
      weights:          optional RewardWeights for scoring (defaults inside score_completion).
      run_dir_root:     parent dir for per-task disposable sandboxes (default: a temp dir under cwd runs).
      log:              line logger (default print).

    Returns the json-serializable dict from `aggregate_selection_report`, plus `n`, `select_mode`, and
    a per-task `runs` mirror. NEVER exports to the dataset (scores via score_completion in a throwaway
    sandbox; run_task is never called)."""
    n = max(1, int(n))
    mode = (select_mode or "execution").lower()
    if run_dir_root is not None:
        run_dir_root = Path(run_dir_root)

    records: list[dict] = []
    for i, tf in enumerate(task_files):
        task = tf if isinstance(tf, Task) else Task.from_yaml(tf)
        prov = provider if provider is not None else (
            provider_factory(task) if provider_factory else None)
        if prov is None:
            raise ValueError("run_selection_bench needs a provider or provider_factory "
                             "(offline: pass a MockProvider / scripted provider).")

        run_dir = (run_dir_root / task.task_id) if run_dir_root is not None else None
        rec = _bench_one_task(task, prov, n, mode, weights, run_dir, log)
        records.append(rec)

    report = selection_metrics.aggregate_selection_report(records)
    report["n"] = n
    report["select_mode"] = mode
    return report


def _bench_one_task(task: Task, provider, n: int, select_mode: str,
                    weights: Optional[RewardWeights], run_dir: Optional[Path], log) -> dict:
    """Sample n candidates for one task, judge each with the REAL verifier, and build its selection
    record. A disposable TaskReward sandbox is prepared once and torn down after; nothing is exported."""
    import tempfile

    if run_dir is None:
        _tmp = tempfile.TemporaryDirectory(prefix=f"selbench-{task.task_id}-")
        run_dir = Path(_tmp.name)
    else:
        _tmp = None
        run_dir.mkdir(parents=True, exist_ok=True)

    tr = TaskReward(task, run_dir, weights)
    try:
        context = build_context(tr.sandbox, task)
        prompt = build_coder_user(task, context, [])
        responses = sample_candidates(provider, CODER_SYSTEM, prompt, n, log=log)

        # Keep only candidates that PARSE into a patch (an unparseable sample can't be a real verdict).
        parsed_texts: list[str] = []
        for r in responses:
            try:
                parse_files_response(r.text)
            except PatchParseError:
                continue
            parsed_texts.append(r.text)

        if not parsed_texts:
            # No parseable candidate -> the selector had nothing to pick; every metric is False.
            if log:
                log(f"  sel-bench {task.task_id}: no parseable candidate (n={n})")
            rec = selection_metrics.per_task_record([], -1, task_id=task.task_id)
            rec["parsed"] = 0
            return rec

        # REAL verifier on EVERY candidate -> the per-candidate executed verdicts (reward = reality).
        _bi, _br, all_results = best_of_n_execution(task, tr.sandbox, parsed_texts, weights)
        verdicts = [bool(r.passed) for r in all_results]

        selected = _select_index(select_mode, task, tr.sandbox, parsed_texts, weights,
                                 all_results, log=log)

        rec = selection_metrics.per_task_record(verdicts, selected, task_id=task.task_id)
        rec["parsed"] = len(parsed_texts)
        if log:
            log(f"  sel-bench {task.task_id}: pass@1={rec['pass_at_1']} "
                f"oracle={rec['oracle']} selector={rec['selector_solved']} "
                f"(picked #{selected}, mode={select_mode})")
        return rec
    finally:
        tr.close()
        if _tmp is not None:
            _tmp.cleanup()
