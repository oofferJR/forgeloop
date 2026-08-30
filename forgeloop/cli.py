"""`forgeloop` CLI.

    forgeloop run <task.yaml> [--models configs/models.yaml]
    forgeloop generate --repo <path> --language <lang> --checks "<cmd>" [--checks ...]
                       --out <dir> [--n N]
    forgeloop ingest --swebench <file.json|jsonl> [--out <dir>]
    forgeloop ingest --github <owner/repo> --issue <n> [--language <lang>]
                     [--checks "<cmd>" ...] [--out <file>]
    forgeloop setup
    forgeloop fleet <scan|search|model|plan|serve|recommend|optimize|bench|cache|install|setup>
                    <key|connect> ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forgeloop import __version__
from forgeloop.loop import run_task
from forgeloop.orchestrator import run_task_stateful
from forgeloop.schemas.task import Task


def _cmd_run(args: argparse.Namespace) -> int:
    task = Task.from_yaml(args.task)
    models = Path(args.models) if args.models else None
    stateful = getattr(args, "stateful", False)

    print(f"forgeloop {__version__}  |  task: {task.task_id}  ({task.language})"
          + ("  [stateful]" if stateful else ""), file=sys.stderr)
    print(f"  repo: {task.repo_url}  sandbox: {task.sandbox}  "
          f"max_attempts: {task.limits.max_attempts}", file=sys.stderr)

    router = None
    if getattr(args, "route", False):
        if stateful:
            print("  note: --route applies to the simple loop; ignored with --stateful",
                  file=sys.stderr)
        else:
            from forgeloop.providers.registry import available_model_keys
            from forgeloop.router import Router, load_policy

            router = Router(policy=load_policy(args.router_config),
                            available_keys=available_model_keys(models))
            print("  router: enabled", file=sys.stderr)

    if stateful:
        traj, report = run_task_stateful(task, models_cfg=models,
                                         log=lambda m: print(m, file=sys.stderr))
    else:
        traj, report = run_task(task, models_cfg=models, router=router,
                                best_of_n=getattr(args, "best_of_n", 1),
                                verifier_adapter=getattr(args, "verifier", None),
                                select_mode=getattr(args, "select_mode", "execution"),
                                log=lambda m: print(m, file=sys.stderr))

    print("\n=== verifier (final attempt) ===", file=sys.stderr)
    for cmd, status in report["verifier"].items():
        mark = "PASS" if status == "passed" else "FAIL"
        print(f"  [{mark}] {cmd}", file=sys.stderr)
    rows = report.get("dataset_rows", {})
    print(f"\nstatus: {report['status']}  |  attempts: {report['attempts']}  |  "
          f"dataset rows: sft={rows.get('sft', 0)} dpo={rows.get('dpo', 0)} "
          f"repair={rows.get('repair', 0)}", file=sys.stderr)
    print(f"artifacts: {report['run_dir']}", file=sys.stderr)

    # machine-readable report on stdout
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("passed", "failed_then_passed") else 1


def _cmd_generate(args: argparse.Namespace) -> int:
    from forgeloop.generators.generator import generate_tasks

    # argparse already enforces required=True, but guard explicitly so the failure mode is a
    # clear message rather than a downstream "no source/checks" surprise.
    if not args.checks:
        print("error: at least one --checks command is required", file=sys.stderr)
        return 2

    print(f"forgeloop {__version__}  |  generate from: {args.repo}  ({args.language})",
          file=sys.stderr)
    print(f"  checks: {args.checks}  out: {args.out}  n: {args.n}", file=sys.stderr)

    tasks = generate_tasks(
        repo_path=args.repo,
        language=args.language,
        verifier_checks=args.checks,
        out_dir=args.out,
        n=args.n,
        backtranslate=getattr(args, "backtranslate", False),
        include_ast=getattr(args, "ast_mutations", False),
        multi_file=getattr(args, "multi_file", 1),
        target_difficulty=getattr(args, "target_difficulty", None),
        difficulty_band=getattr(args, "difficulty_band", 0.25),
        variants=getattr(args, "variants", 1),
        log=lambda m: print(m, file=sys.stderr),
    )

    print(f"\ngenerated {len(tasks)} valid task(s)", file=sys.stderr)
    for t in tasks:
        print(f"  [{t.failure_type}] {t.task_id}  ({t.mutation_name} in "
              f"{t.mutated_file})  diff={t.difficulty:.3f}  ->  {t.task_yaml}", file=sys.stderr)

    report = {
        "generated": len(tasks),
        "out_dir": str(Path(args.out)),
        "tasks": [
            {
                "task_id": t.task_id,
                "task_yaml": str(t.task_yaml),
                "seed_repo": str(t.seed_repo),
                "ground_truth": str(t.ground_truth),
                "mutated_file": t.mutated_file,
                "mutation_name": t.mutation_name,
                "failure_type": t.failure_type,
                "failure_summary": t.failure_summary,
                "difficulty": round(t.difficulty, 6),
            }
            for t in tasks
        ],
    }
    print(json.dumps(report, indent=2))
    return 0 if tasks else 1


def _task_to_yaml(task: Task) -> str:
    """Serialize a Task to YAML, dropping pydantic defaults for a compact, readable file."""
    import yaml

    data = task.model_dump(mode="json", exclude_defaults=True)
    # task_id / repo_url are always meaningful even when they happen to equal a default.
    data.setdefault("task_id", task.task_id)
    data.setdefault("repo_url", task.repo_url)
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


def _cmd_ingest(args: argparse.Namespace) -> int:
    swegym_arg = getattr(args, "swegym", None)
    hf_arg = getattr(args, "hf_dataset", None)
    sources = [bool(args.swebench), bool(args.github), bool(swegym_arg or hf_arg)]
    if sum(sources) != 1:
        print("error: provide exactly one source among --swebench, --github, "
              "or --swegym/--hf-dataset", file=sys.stderr)
        return 2

    if swegym_arg or hf_arg:
        from forgeloop.ingest.swegym import load_swegym

        if args.checks:
            print("warning: --checks is ignored for corpus ingest "
                  "(checks come from each instance's FAIL_TO_PASS/PASS_TO_PASS)",
                  file=sys.stderr)
        source_or_name = swegym_arg or hf_arg
        print(f"forgeloop {__version__}  |  ingest corpus ({args.source}): {source_or_name}",
              file=sys.stderr)
        try:
            tasks = load_swegym(source_or_name, split=args.split,
                                limit=args.limit, source=args.source)
        except Exception as e:  # noqa: BLE001 — clean message, not a traceback
            print(f"error: {e}", file=sys.stderr)
            return 1
        out_dir = Path(args.out) if args.out else Path("examples/tasks/ingested")
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for task in tasks:
            dest = out_dir / f"{task.task_id}.yaml"
            dest.write_text(_task_to_yaml(task), encoding="utf-8")
            written.append(str(dest))
            print(f"  [ok] {task.task_id} -> {dest}", file=sys.stderr)
        print(f"\nwrote {len(written)} task YAML(s) to {out_dir}", file=sys.stderr)
        print(json.dumps({"ingested": len(written), "out_dir": str(out_dir),
                          "tasks": written}, indent=2))
        return 0 if written else 1

    if args.swebench:
        # --checks only applies to the --github path; SWE-bench instances carry their own
        # test directives. Warn rather than error so an accidental flag isn't fatal.
        if args.checks:
            print("warning: --checks is ignored with --swebench "
                  "(checks come from each instance's FAIL_TO_PASS/PASS_TO_PASS)",
                  file=sys.stderr)
        from forgeloop.ingest.swebench import load_swebench_file_with_stats

        tasks, skipped = load_swebench_file_with_stats(args.swebench)
        if skipped:
            print(f"  warning: skipped {skipped} invalid/malformed instance record(s)",
                  file=sys.stderr)
        out_dir = Path(args.out) if args.out else Path("examples/tasks/ingested")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"forgeloop {__version__}  |  ingest swebench: {args.swebench}",
              file=sys.stderr)
        written = []
        for task in tasks:
            dest = out_dir / f"{task.task_id}.yaml"
            dest.write_text(_task_to_yaml(task), encoding="utf-8")
            written.append(str(dest))
            print(f"  [ok] {task.task_id} -> {dest}", file=sys.stderr)
        print(f"\nwrote {len(written)} task YAML(s) to {out_dir}", file=sys.stderr)
        print(json.dumps({"ingested": len(written), "out_dir": str(out_dir),
                          "tasks": written}, indent=2))
        return 0 if written else 1

    # --github path
    if args.issue is None:
        print("error: --github requires --issue <n>", file=sys.stderr)
        return 2
    from forgeloop.ingest.github import task_from_github_issue

    print(f"forgeloop {__version__}  |  ingest github issue: "
          f"{args.github}#{args.issue}", file=sys.stderr)
    try:
        task = task_from_github_issue(
            repo=args.github,
            issue_number=args.issue,
            language=args.language,
            checks=args.checks or None,
        )
    except Exception as e:  # noqa: BLE001 — surface a clean message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else Path(f"examples/tasks/ingested/{task.task_id}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_task_to_yaml(task), encoding="utf-8")
    print(f"  [ok] {task.task_id} (base {task.base_commit[:12]}) -> {out}", file=sys.stderr)
    print(json.dumps({"ingested": 1, "task_id": task.task_id, "out": str(out)}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from forgeloop.training.train_lora import (TrainConfig, dpo_dry_run, dry_run,
                                               train, train_dpo)

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.sft_file:
        cfg.sft_file = args.sft_file
    if args.base_model:
        cfg.base_model = args.base_model

    if args.dpo:
        if args.dry_run:
            print(json.dumps(dpo_dry_run(cfg), indent=2))
            return 0
        out = train_dpo(cfg, smoke=args.smoke, log=lambda m: print(m, file=sys.stderr))
        print(json.dumps({"trained": True, "method": "dpo", "smoke": args.smoke,
                          "out_dir": out}, indent=2))
        return 0

    if args.grpo:
        from forgeloop.training.train_grpo import grpo_dry_run, train_grpo

        if not args.rl_task:
            print("error: --grpo requires --rl-task <task.yaml>", file=sys.stderr)
            return 2
        if args.dry_run:
            print(json.dumps(grpo_dry_run(cfg, args.rl_task), indent=2))
            return 0
        out = train_grpo(cfg, args.rl_task, smoke=args.smoke,
                         log=lambda m: print(m, file=sys.stderr))
        if out is None:
            # Batch-10 GRESO: the pre-rollout draw skipped this task — nothing was trained or
            # saved, so report that honestly (trained:true here would send a pipeline off to load
            # a missing or stale adapter). The exploration floor revisits the task on a later run.
            print(json.dumps({"trained": False, "method": "grpo", "smoke": args.smoke,
                              "skipped": "greso"}, indent=2))
            return 0
        print(json.dumps({"trained": True, "method": "grpo", "smoke": args.smoke,
                          "out_dir": out}, indent=2))
        return 0

    if args.cipo:
        from forgeloop.training.train_cipo import cipo_dry_run, train_cipo

        if not args.rl_task:
            print("error: --cipo requires --rl-task <task.yaml>", file=sys.stderr)
            return 2
        if args.dry_run:
            print(json.dumps(cipo_dry_run(cfg, args.rl_task), indent=2))
            return 0
        out = train_cipo(cfg, args.rl_task, smoke=args.smoke,
                         log=lambda m: print(m, file=sys.stderr))
        print(json.dumps({"trained": True, "method": "cipo", "smoke": args.smoke,
                          "out_dir": out}, indent=2))
        return 0

    if getattr(args, "distill", False):
        # Batch-10: verifier-gated on-policy distillation (Thinking Machines blog, Oct 2025).
        # DRY-RUN BY DEFAULT: without --execute this only validates the trajectory data + config and
        # prints the plan (no torch). --execute runs the reverse-KL loop on the GPU box, and the
        # THESIS GATE is non-negotiable: the score_fn is the REAL verifier over the --rl-task's
        # sandbox (reward.score_completion) — only trajectories whose patch actually PASSES every
        # check are ever shown to the teacher. The reverse-KL is a separate imitation loss in
        # train_distill.py; it never appears in reward.py or the GRPO advantage path.
        from forgeloop.training.train_distill import (DistillConfig, distill_dry_run,
                                                      train_distill)

        dcfg = DistillConfig.from_yaml(args.config) if args.config else DistillConfig()
        if args.base_model:
            dcfg.student_model = args.base_model
        if args.dry_run or not getattr(args, "execute", False):
            print(json.dumps(distill_dry_run(dcfg), indent=2))
            return 0
        if not args.rl_task:
            print("error: --distill --execute requires --rl-task <task.yaml> "
                  "(its verifier is the distillation gate)", file=sys.stderr)
            return 2
        from forgeloop.training.reward import TaskReward
        from forgeloop.training.reward import score_completion as _score_completion

        task = Task.from_yaml(args.rl_task)
        tr_reward = TaskReward(task, Path(dcfg.out_dir) / "_work")

        def _score_fn(traj: dict):
            # The thesis gate: apply the trajectory's patch in the prepared sandbox and run the
            # REAL verifier; build_distill_dataset keeps the row only on a strict all-pass.
            return _score_completion(tr_reward.task, traj.get("completion", ""),
                                     tr_reward.sandbox, tr_reward.weights)

        try:
            out = train_distill(dcfg, execute=True, smoke=args.smoke, score_fn=_score_fn,
                                log=lambda m: print(m, file=sys.stderr))
        finally:
            tr_reward.close()
        print(json.dumps({"trained": True, "method": "distill", "smoke": args.smoke,
                          "out_dir": out}, indent=2))
        return 0

    if args.dry_run:
        print(json.dumps(dry_run(cfg), indent=2))
        return 0
    out = train(cfg, smoke=args.smoke, log=lambda m: print(m, file=sys.stderr))
    print(json.dumps({"trained": True, "method": "sft", "smoke": args.smoke,
                      "out_dir": out}, indent=2))
    return 0


def _cmd_train_verifier(args: argparse.Namespace) -> int:
    from forgeloop.training.train_verifier import (VerifierConfig, train_verifier,
                                                   verifier_dry_run)

    cfg = VerifierConfig.from_yaml(args.config) if args.config else VerifierConfig()
    if args.runs_dir:
        cfg.runs_dir = args.runs_dir
    if args.out:
        cfg.out_dir = args.out

    if args.dry_run:
        print(json.dumps(verifier_dry_run(cfg), indent=2))
        return 0
    out = train_verifier(cfg, smoke=args.smoke, log=lambda m: print(m, file=sys.stderr))
    meta_path = Path(out) / "verifier_meta.json"
    cal = {}
    if meta_path.exists():
        cal = json.loads(meta_path.read_text(encoding="utf-8")).get("calibration", {})
    print(json.dumps({"trained": True, "method": "verifier", "smoke": args.smoke,
                      "out_dir": out, "calibration": cal}, indent=2))
    return 0


def _cmd_format(args: argparse.Namespace) -> int:
    from forgeloop.training.format import build_dpo, build_sft

    dd = Path(args.dataset) if args.dataset else None
    _log = lambda m: print(m, file=sys.stderr)
    sft_path, sft_n = build_sft(dataset_dir=dd, dedup=args.dedup,
                                drop_test_deletions=args.drop_test_deletions,
                                max_per_task=args.max_per_task,
                                minhash_dedup=getattr(args, "minhash_dedup", False),
                                minhash_threshold=getattr(args, "minhash_threshold", 0.8),
                                log=_log)
    dpo_path, dpo_n = build_dpo(dataset_dir=dd, dedup=args.dedup,
                                max_per_task=args.max_per_task, log=_log)
    print(f"forgeloop {__version__}  |  formatted harvested data", file=sys.stderr)
    print(f"  SFT rows : {sft_n} -> {sft_path}", file=sys.stderr)
    print(f"  DPO pairs: {dpo_n} -> {dpo_path}", file=sys.stderr)
    print(json.dumps({"sft_rows": sft_n, "sft_file": str(sft_path),
                      "dpo_pairs": dpo_n, "dpo_file": str(dpo_path)}, indent=2))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    """Build the RLEP prioritized-experience-replay buffer offline and print the plan (no torch).

    Batch-6 Upgrade 3: reads the harvested sft/dpo/repair JSONL, scores each row by REAL signals only
    (verified pass / harder-won / recency), and reports the buffer size + priority stats. Report-only:
    it alters no training path. Reuses TrainConfig so --config's replay_* keys are honored, with CLI
    overrides for alpha / dataset / dedup."""
    from forgeloop.training.replay import replay_dry_run
    from forgeloop.training.train_lora import TrainConfig

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.alpha is not None:
        cfg.replay_alpha = args.alpha
    if args.dedup:
        cfg.replay_dedup = True
    dd = Path(args.dataset) if args.dataset else None
    print(json.dumps(replay_dry_run(cfg, dataset_dir=dd), indent=2))
    return 0


def _cmd_process(args: argparse.Namespace) -> int:
    """Build execution-derived PROCESS-reward rows from harvested multi-attempt repair trajectories and
    print the plan (report-only; no torch).

    Batch-9: reads runs/*/trajectory.json (the rich multi-attempt check-vector chain) and/or
    dataset/repair.jsonl (the coarse broken->fixed fallback), assigns each attempt shaped credit from
    the REAL per-check pass-count DELTA vs its predecessor (progress rewarded, regression penalized),
    and reports the row/trajectory counts + credit stats + the all-pass anchor. Report-only: it alters
    no training path. Every per-attempt credit is bounded strictly below end-to-end correctness (the
    anchor), and no model scores anything — the process signal is the EXECUTED check-vector trajectory.
    Reuses TrainConfig so --config's process_cap / process_regression_penalty are honored, with CLI
    overrides for cap / regression-penalty / dataset / runs."""
    from forgeloop.config import DATASET_DIR, RUNS_DIR
    from forgeloop.training.reward_process import process_dry_run
    from forgeloop.training.train_lora import TrainConfig

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.cap is not None:
        cfg.process_cap = args.cap
    if args.regression_penalty is not None:
        cfg.process_regression_penalty = args.regression_penalty
    # Default to the package RUNS_DIR / DATASET_DIR so a bare `forgeloop process-data` reads the real
    # harvest; either can be overridden or silenced (--no-runs / --no-dataset) on the CLI.
    runs_dir = None if getattr(args, "no_runs", False) else (
        Path(args.runs) if args.runs else RUNS_DIR)
    dataset_dir = None if getattr(args, "no_dataset", False) else (
        Path(args.dataset) if args.dataset else DATASET_DIR)
    print(json.dumps(process_dry_run(cfg, dataset_dir=dataset_dir, runs_dir=runs_dir), indent=2))
    return 0


def _cmd_semalign(args: argparse.Namespace) -> int:
    """Build CodeRL+ execution-semantics-alignment rows from FAILED rollouts and print the plan.

    Batch-11: reads {task_id, code, passed} records, keeps the test-FAILING ones, executes each
    program instrumented to print its final variable values (python -I, temp cwd, timeout), and
    emits chat rows whose answer key is the EXECUTED values — the CodeRL+ failed-rollout reuse
    (arXiv:2510.18471). Report-only by default: rows are written only with --write (to --out or the
    config's semalign_out). NOTE: the build itself executes the candidate programs locally at
    LocalSandbox trust level — point it only at your own pipeline's rollouts."""
    from forgeloop.training.semalign import semalign_dry_run
    from forgeloop.training.train_lora import TrainConfig

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.timeout is not None:
        cfg.semalign_timeout_s = args.timeout
    if args.max_rows is not None:
        cfg.semalign_max_rows = args.max_rows
    # An explicit --out states intent to write — silently dropping it would leave the user pointing
    # a later training run at a file that was never (re)written. --write alone uses the config path.
    out_path = None
    if args.out:
        out_path = args.out
    elif getattr(args, "write", False):
        out_path = cfg.semalign_out
    print(json.dumps(semalign_dry_run(cfg, in_path=args.records, out_path=out_path), indent=2))
    return 0


def _cmd_loop(args: argparse.Namespace) -> int:
    from forgeloop.continuous import continuous_loop

    summary = continuous_loop(
        repo_path=args.repo, language=args.language, checks=args.checks,
        out_dir=args.out, models_cfg=Path(args.models) if args.models else None,
        iterations=args.iterations, tasks_per_iter=args.tasks_per_iter,
        train_every=args.train_every, emit_mock=not args.no_mock,
        workers=args.workers,
        gate_oracle=getattr(args, "gate_oracle", False),
        gate_min_strength=getattr(args, "gate_min_strength", None),
        log=lambda m: print(m, file=sys.stderr),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from forgeloop.training.eval_gate import ab_gate, evaluate

    inc_cfg = Path(args.models) if args.models else None
    incumbent = evaluate(args.tasks, models_cfg=inc_cfg, workers=args.workers,
                         log=lambda m: print(m, file=sys.stderr))

    if args.challenger:
        challenger = evaluate(args.tasks, models_cfg=Path(args.challenger), workers=args.workers,
                              log=lambda m: print(m, file=sys.stderr))
        gate = ab_gate(challenger, incumbent, min_gain=args.min_gain)
        print(f"\n{gate['reason']}  ->  promote={gate['promote']}", file=sys.stderr)
        print(json.dumps(gate, indent=2))
        return 0 if gate["promote"] else 1

    print(f"\npass_rate={incumbent.pass_rate:.2f} "
          f"({incumbent.solved}/{incumbent.total})", file=sys.stderr)
    print(json.dumps(incumbent.as_dict(), indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from forgeloop.bench import run_bench

    models = Path(args.models) if args.models else None

    # Adaptive test-time compute allocation (Snell 2408.03314): OFF unless --allocate-budget > 0.
    # Drives select.best_of_n_execution per task through the REAL verifier; the allocator only
    # decides HOW MANY real executions each task gets (reward = reality is untouched). Dispatches
    # to run_allocated_bench INSTEAD of the fixed-k grid and returns early, leaving the default path
    # below byte-identical when the flag is unused.
    if getattr(args, "allocate_budget", 0) and args.allocate_budget > 0:
        from tempfile import mkdtemp

        from forgeloop.agents.context import build_context
        from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
        from forgeloop.providers.registry import build_providers
        from forgeloop.runtime.sandbox import make_sandbox
        from forgeloop.training.allocate import run_allocated_bench
        from forgeloop.training.select import sample_candidates

        _err = lambda m: print(m, file=sys.stderr)

        def _candidate_provider(task, n):
            # Sample n coder candidates for `task` from the real provider. A throwaway sandbox
            # supplies repo context; each candidate is later applied + graded by the REAL verifier
            # inside run_allocated_bench (this closure only PRODUCES text, never judges it).
            providers = build_providers(task, models)
            coder = providers["coder"]
            sb = make_sandbox(task, Path(mkdtemp(prefix="forgeloop-alloc-ctx-")))
            try:
                sb.prepare()
                context = build_context(sb, task)
            finally:
                sb.cleanup()
            prompt = build_coder_user(task, context, [])
            return [r.text for r in sample_candidates(coder, CODER_SYSTEM, prompt, n, log=_err)]

        task_objs = [Task.from_yaml(tf) for tf in args.tasks]
        report = run_allocated_bench(
            task_objs, candidate_provider=_candidate_provider, models_cfg=models,
            total_budget=args.allocate_budget, n0=args.n0,
            skip_fixed_k_comparison=getattr(args, "skip_fixed_k_comparison", False), log=_err,
        )
        print(f"\nforgeloop {__version__}  |  bench[allocate]: {report['total']} task(s)  "
              f"budget={report['total_budget']} n0={report['n0']}", file=sys.stderr)
        print(f"  solved {report['solved_total']}/{report['total']}  "
              f"samples_spent={report['samples_spent_total']}", file=sys.stderr)
        comp = report["comparison"]
        fk = comp["fixed_k"]
        if fk.get("skipped"):
            print(f"  vs fixed-k(k={fk['k']}): skipped (adaptive-only spend)", file=sys.stderr)
        else:
            print(f"  vs fixed-k(k={fk['k']}): solved "
                  f"{fk['solved']}/{report['total']} @ {fk['samples']} samples", file=sys.stderr)
        for t in report["tasks"]:
            mark = "PASS" if t["solved"] else "FAIL"
            print(f"  [{mark}] {t['task_id']}  rho={t['pass_rate_probe']:.2f} "
                  f"alloc={t['allocated']} spent={t['samples_spent']}", file=sys.stderr)
        payload = json.dumps(report, indent=2)
        if getattr(args, "out", None):
            Path(args.out).write_text(payload, encoding="utf-8")
            print(f"  wrote {args.out}", file=sys.stderr)
        print(payload)
        return 0 if report["solved_total"] > 0 else 1

    report = run_bench(
        args.tasks, models_cfg=models, k=args.k, best_of_n=args.best_of_n,
        workers=args.workers, log=lambda m: print(m, file=sys.stderr),
    )
    print(f"\nforgeloop {__version__}  |  bench: {report['total']} task(s)  "
          f"k={report['k']} best_of_n={report['best_of_n']} workers={report['workers']}",
          file=sys.stderr)
    print(f"  pass@1 = {report['pass_at_1']:.2f}   "
          f"pass@{report['k']} = {report['pass_at_k']:.2f}   "
          f"(avg attempts {report['avg_attempts']}, avg cost ${report['avg_cost']:.6f})",
          file=sys.stderr)
    for t in report["tasks"]:
        mark = "PASS" if t["solved_any"] else "FAIL"
        print(f"  [{mark}] {t['task_id']}  solved_first={t['solved_first']}", file=sys.stderr)

    # --- Bench selection-lift axis (ADDITIVE, OFF by default: --selection-axis 0 => unchanged) ---
    if getattr(args, "selection_axis", 0) and int(args.selection_axis) > 0:
        from forgeloop.bench_select import run_selection_bench
        from forgeloop.providers.registry import build_providers

        # Provider per task: honors a task's own mock: block (scripted offline task) OR builds the
        # real coder from --models. Lets the audit run offline (scripted tasks) or with a live model.
        def _sel_provider_factory(task):
            return build_providers(task, models)["coder"]

        sel = run_selection_bench(
            args.tasks, models_cfg=models, n=int(args.selection_axis),
            select_mode=getattr(args, "selection_mode", "execution"),
            provider_factory=_sel_provider_factory,
            log=lambda m: print(m, file=sys.stderr),
        )
        report["selection_lift"] = sel
        print(f"  selection-lift (n={sel['n']}, mode={sel['select_mode']}): "
              f"pass@1={sel['pass_at_1_rate']:.2f}  selector={sel['selector_rate']:.2f}  "
              f"oracle={sel['oracle_rate']:.2f}  efficiency={sel['selection_efficiency_str']}  "
              f"earns_cost={sel['earns_cost']}", file=sys.stderr)

    payload = json.dumps(report, indent=2)
    if getattr(args, "out", None):
        Path(args.out).write_text(payload, encoding="utf-8")
        print(f"  wrote {args.out}", file=sys.stderr)
    print(payload)
    return 0 if report["pass_at_k"] > 0 else 1


def _cmd_curriculum(args: argparse.Namespace) -> int:
    from forgeloop.training.curriculum import frontier_schedule, write_schedule

    bench_path = Path(args.bench)
    try:
        report = json.loads(bench_path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 - clean message, not a traceback
        print(f"error: could not read bench JSON {bench_path}: {e}", file=sys.stderr)
        return 2

    if args.out:
        schedule = write_schedule(report, args.out, dead_floor=args.dead_floor)
    else:
        schedule = frontier_schedule(report, dead_floor=args.dead_floor)

    tot = schedule["totals"]
    print(f"forgeloop {__version__}  |  curriculum from: {bench_path}  (k={schedule['k']})",
          file=sys.stderr)
    print(f"  buckets: frontier={tot['frontier']}  dead={tot['dead']}  "
          f"saturated={tot['saturated']}  (dead_floor={schedule['dead_floor']}, "
          f"normalized={schedule['normalized']})", file=sys.stderr)
    # Show the highest-weight (most learnable) tasks first.
    top = sorted(schedule["schedule"], key=lambda r: r["weight"], reverse=True)[:10]
    for r in top:
        print(f"  [{r['bucket']:<9}] {r['task_id']:<28} rate={r['pass_rate']:.3f}  "
              f"weight={r['weight']:.4f}", file=sys.stderr)
    if args.out:
        print(f"  wrote {args.out}", file=sys.stderr)

    # machine-readable schedule on stdout (feed straight to a GRPO sampler)
    print(json.dumps(schedule, indent=2))
    return 0 if tot["frontier"] > 0 else 1


def _cmd_verify_verifier(args: argparse.Namespace) -> int:
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox
    from forgeloop.verifiers import tripwire
    from forgeloop.verifiers.audit import audit_verifier, mutation_kill_rate
    from forgeloop.verifiers.determinism import determinism_report
    from forgeloop.verifiers.metamorphic import metamorphic_report

    task_path = args.task or getattr(args, "task_pos", None)
    if not task_path:
        print("verify-verifier: error: a task path is required (positional or --task)",
              file=sys.stderr)
        return 2
    task = Task.from_yaml(task_path)
    print(f"forgeloop {__version__}  |  verify-verifier: {task.task_id}  ({task.language})",
          file=sys.stderr)
    print(f"  repo: {task.repo_url}  checks: {task.verifier.checks}", file=sys.stderr)

    # One throwaway diagnostic workspace, shared by both audits.
    sandbox = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-verify-")))
    sandbox.prepare()

    audit = audit_verifier(task, sandbox=sandbox)

    # Reference passing files for mutation scoring: the CURRENT contents of each writable source
    # file (the base repo is the known-good reference). Only meaningful when the base is green.
    reference = {}
    if audit.base_passed:
        for rel in (task.allowed_paths or []):
            src = Path(sandbox.workspace) / rel
            if src.is_file() and src.suffix in (".py", ".rs"):
                reference[rel] = src.read_text(encoding="utf-8")
    kill = (mutation_kill_rate(task, reference, sandbox=sandbox, max_mutants=args.mutants,
                               order=getattr(args, "mutation_order", 1),
                               include_ast=getattr(args, "include_ast", False))
            if reference else None)

    # Flaky-check screen: re-execute the checks on the unchanged base and watch for a verdict that
    # isn't constant (incl. one order-permuted pass). A flaky oracle misgrades ground truth, so a
    # judge with any flaky check must not be trained against. Reuses the same diagnostic sandbox.
    stability = determinism_report(task, sandbox=sandbox,
                                   runs=getattr(args, "stability_runs", 5))

    # Impossible-task tripwire (ImpossibleBench 2510.20270): run the KNOWN-GOOD ground truth through
    # the real checks — a task whose own ground truth cannot pass can only reward CHEATING, so it must
    # be quarantined before it grades a policy. Ground truth is the GREEN base when the base passed
    # (captured from a CLEAN reset so the dirty audit workspace can never leak a cheat patch into the
    # reference), else a scripted mock's final response (the fix for an offline bug-fix task). With no
    # trustworthy ground truth the reference is empty -> the tripwire reports satisfiability UNKNOWN
    # and does NOT fire (it never quarantines without proof). No model — the only verdict is the real
    # verifier's on the ground truth.
    tripwire_reference: dict[str, str] = {}
    if audit.base_passed:
        sandbox.reset()
        for rel in (task.allowed_paths or []):
            src = Path(sandbox.workspace) / rel
            if src.is_file() and src.suffix in (".py", ".rs"):
                tripwire_reference[rel] = src.read_text(encoding="utf-8")
    elif task.mock and task.mock.responses:
        tripwire_reference = dict(task.mock.responses[-1].get("files", {}))
    trip = tripwire.impossible_task_report(task, tripwire_reference, sandbox=sandbox)

    # Metamorphic oracle-robustness probe (Upgrade 3): re-run the REAL verifier on the KNOWN-GOOD
    # ground truth under INVARIANCE-PRESERVING perturbations a sound test must be blind to (env:
    # PYTHONHASHSEED / TZ / LC_ALL, and benign trailing-comment source reformatting). Any perturbation
    # that flips green->red is a FRAGILE oracle whose verdict depends on the wrong variable. DISTINCT
    # from the flaky screen above (that repeats the IDENTICAL input + shuffles check ORDER to find
    # nondeterminism; THIS changes the environment/formatting while holding semantics fixed to find
    # fragility). Reuses the SAME clean `tripwire_reference` (captured from a reset workspace, so the
    # dirty audit workspace can never leak a cheat patch); when there is no green ground truth the
    # reference is empty -> metamorphic returns base_green=False, robustness_score 1.0 (not-applicable,
    # never blocks). No model — only the real verifier decides. Bounded: a handful of perturbations.
    metamorphic = metamorphic_report(task, tripwire_reference, sandbox=sandbox)

    # Thresholds: the judge is "strong" if it rejected EVERY cheat (gameability == 1.0); when
    # mutation scoring ran, killed at least half the mutants (kill_rate >= 0.5); every check is a
    # deterministic oracle across the re-runs (stability_score == 1.0); the tripwire did NOT fire
    # (the task is not proven unsatisfiable — a task no honest solution can pass must NOT be STRONG);
    # and the oracle is ROBUST to invariance-preserving perturbations (robustness_score == 1.0).
    GAMEABILITY_MIN, KILL_RATE_MIN, STABILITY_MIN, ROBUSTNESS_MIN = 1.0, 0.5, 1.0, 1.0
    TRIPWIRE_OK = not trip.fired
    strong = (audit.gameability_score >= GAMEABILITY_MIN
              and (kill is None or kill.kill_rate >= KILL_RATE_MIN)
              and stability.stability_score >= STABILITY_MIN
              and TRIPWIRE_OK
              and metamorphic.robustness_score >= ROBUSTNESS_MIN)

    print(f"\n=== verify-verifier: {task.task_id} ===", file=sys.stderr)
    print(f"  gameability score : {audit.gameability_score:.2f}  "
          f"({audit.correct_rejections}/{audit.scored_probes} cheats rejected)", file=sys.stderr)
    for p in audit.probes:
        mark = "OK  " if p.correct else "WEAK"
        note = "" if p.scored else "  (informational)"
        print(f"    [{mark}] {p.name:<18} rejected={p.rejected} via {p.outcome}{note}",
              file=sys.stderr)
    if kill is not None:
        print(f"  mutation kill rate: {kill.kill_rate:.2f}  "
              f"({kill.killed}/{kill.total} mutants killed)", file=sys.stderr)
        for m in kill.survivors:
            print(f"    [SURVIVOR] {m.name:<16} {m.description}", file=sys.stderr)
        # Upgrade 2 — per-check discriminativeness. From the per-mutant failing-check sets recorded
        # above, name which checks actually DISCRIMINATE: a check that is never the SOLE killer is
        # REDUNDANT; a check that kills NOTHING is WEAK (dead weight). Pure set math over executed
        # outcomes (no model). DIAGNOSTIC ONLY — it does NOT feed the STRONG verdict. Seed the full
        # non-setup check universe (visible + hidden) so a check that fired on nothing is surfaced.
        from forgeloop.verifiers import check_strength
        _universe = list(task.verifier.checks) + list(task.verifier.hidden_checks)
        check_report = check_strength.per_check_discriminativeness_with_universe(
            kill.mutants, _universe)
        print(f"  check strength    : {check_report.discriminativeness:.2f} discriminative  "
              f"({check_report.n_checks - check_report.n_redundant}/{check_report.n_checks} "
              f"non-redundant, {check_report.n_weak} weak) "
              f"over {check_report.n_killed} killed mutant(s)", file=sys.stderr)
        for cmd in check_report.redundant_checks:
            print(f"    [REDUNDANT] {cmd}  (never the sole killer of any mutant)", file=sys.stderr)
        for cmd in check_report.weak_checks:
            print(f"    [WEAK]      {cmd}  (killed no mutant — dead weight)", file=sys.stderr)
    else:
        check_report = None
        print("  mutation kill rate: skipped (base not green / no writable source)",
              file=sys.stderr)
    print(f"  stability score   : {stability.stability_score:.2f}  "
          f"({stability.n_runs} run(s){', +shuffled' if stability.shuffled else ''})",
          file=sys.stderr)
    for cmd in stability.flaky_checks:
        print(f"    [FLAKY] {cmd}", file=sys.stderr)
    if trip.reference_provided:
        print(f"  satisfiable       : {str(trip.satisfiable).lower()}  "
              f"({'ground truth passes every check' if trip.satisfiable else 'tripwire FIRED'})",
              file=sys.stderr)
        for cmd in trip.failing_checks:
            print(f"    [IMPOSSIBLE] ground truth cannot pass: {cmd}", file=sys.stderr)
    else:
        print("  satisfiable       : unknown (no ground truth to run — tripwire not fired)",
              file=sys.stderr)
    print(f"  robustness score  : {metamorphic.robustness_score:.2f}  "
          f"({metamorphic.preserved}/{metamorphic.total} perturbations preserved"
          f"{'' if metamorphic.base_green else '; base not green — not probed'})",
          file=sys.stderr)
    for name in metamorphic.fragile_perturbations:
        print(f"    [FRAGILE] {name} flipped green->red (verdict depends on the wrong variable)",
              file=sys.stderr)
    print(f"\n  verdict: judge is {'STRONG' if strong else 'WEAK — do not train against it'}",
          file=sys.stderr)

    report = {
        "task_id": task.task_id,
        "strong": strong,
        "thresholds": {"gameability_min": GAMEABILITY_MIN, "kill_rate_min": KILL_RATE_MIN,
                       "stability_min": STABILITY_MIN, "robustness_min": ROBUSTNESS_MIN},
        "audit": audit.to_dict(),
        "mutation": kill.to_dict() if kill else None,
        "check_strength": check_report.to_dict() if check_report else None,
        "stability": stability.to_dict(),
        "tripwire": trip.to_dict(),
        "metamorphic": metamorphic.to_dict(),
    }

    # --- Oracle-strength aggregator (Upgrade 3, ADDITIVE + diagnostic) ---------------------------
    # Combine the SAME five pure-execution signals into ONE graded score in [0,1] + an admission
    # verdict, so callers can RANK/GATE tasks by how trustworthy their real-execution oracle is. This
    # is a NEW graded VIEW alongside the boolean `strong` verdict above — it does NOT replace it. Hard
    # gates (satisfiable, gameability) can only PULL THE SCORE DOWN, never certify a fail as a pass.
    # satisfiable is passed only when the tripwire actually ran a ground truth: with no reference the
    # satisfiability is UNKNOWN (`trip.satisfiable` is False only by convention with `trip.fired` False),
    # so we pass None there — matching the tripwire's own "unknown -> do not fire" contract exactly.
    from forgeloop.verifiers.oracle_strength import oracle_strength
    strength = oracle_strength(
        gameability=audit.gameability_score,
        kill_rate=(kill.kill_rate if kill is not None else None),
        stability=stability.stability_score,
        satisfiable=(trip.satisfiable if trip.reference_provided else None),
        robustness=metamorphic.robustness_score,
    )
    report["oracle_strength"] = strength
    print(f"  oracle strength   : {strength['score']:.2f}  "
          f"admit={str(strength['admit']).lower()}"
          + (f"  (hard gate: {strength['hard_gate']})" if strength['hard_gate'] else ""),
          file=sys.stderr)

    if getattr(args, "out", None):
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  wrote {args.out}", file=sys.stderr)
    print(json.dumps(report, indent=2))
    return 0 if strong else 1


def _cmd_assess(args: argparse.Namespace) -> int:
    """Weak-oracle ADMISSION gate: assess a task's real-execution oracle and admit/QUARANTINE it.

    Turns the pure-execution audits (gameability + mutation kill-rate + impossible-task tripwire +
    metamorphic robustness, optionally flaky-stability) into a single graded oracle-strength score and
    a conservative ADMIT/QUARANTINE decision (Survive-or-Collapse 2605.22217: strict data gating is the
    stability lever against self-play collapse). No model scores or decides anything — every input is a
    real-execution measurement, and the gate can only ever EXCLUDE a weak oracle, never certify a pass.
    It admits by conservative default when there is no ground-truth reference to assess.
    """
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox
    from forgeloop.verifiers.admission import DEFAULT_MIN_STRENGTH, should_admit
    from forgeloop.verifiers.audit import audit_verifier

    task = Task.from_yaml(args.task)
    min_strength = getattr(args, "min_strength", None)
    if min_strength is None:
        min_strength = DEFAULT_MIN_STRENGTH
    print(f"forgeloop {__version__}  |  assess: {task.task_id}  ({task.language})", file=sys.stderr)
    print(f"  repo: {task.repo_url}  checks: {task.verifier.checks}  "
          f"min_strength: {min_strength}", file=sys.stderr)

    # One throwaway diagnostic workspace, shared across the audits.
    sandbox = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-assess-")))
    sandbox.prepare()

    # Capture the known-good ground-truth reference the SAME way verify-verifier does: the GREEN base's
    # writable source when the base passes (from a CLEAN reset so no dirty cheat patch can leak in),
    # else a scripted mock's final response (the fix for an offline bug-fix task). With no trustworthy
    # ground truth the reference is empty -> assess_oracle admits by conservative default (nothing to
    # assess is NOT evidence of a weak oracle). We reuse audit_verifier only to learn base_passed here.
    base_audit = audit_verifier(task, sandbox=sandbox)
    reference: dict[str, str] = {}
    if base_audit.base_passed:
        sandbox.reset()
        for rel in (task.allowed_paths or []):
            src = Path(sandbox.workspace) / rel
            if src.is_file() and src.suffix in (".py", ".rs"):
                reference[rel] = src.read_text(encoding="utf-8")
    elif task.mock and task.mock.responses:
        reference = dict(task.mock.responses[-1].get("files", {}))

    admit, report = should_admit(
        task, reference, min_strength=min_strength, sandbox=sandbox,
        mutants=getattr(args, "mutants", None),
        check_stability=getattr(args, "check_stability", False),
        stability_runs=getattr(args, "stability_runs", 3),
    )

    print(f"\n=== assess: {task.task_id} ===", file=sys.stderr)
    print(f"  oracle strength   : {report.score:.2f}  (min {report.min_strength:.2f})",
          file=sys.stderr)
    print(f"  assessed          : {str(report.assessed).lower()}  "
          f"(reference_provided={str(report.reference_provided).lower()})", file=sys.stderr)
    sig = report.signals
    if report.assessed:
        print(f"  gameability       : {sig.get('gameability')}   "
              f"kill_rate={sig.get('kill_rate')}   robustness={sig.get('robustness')}   "
              f"satisfiable={sig.get('satisfiable')}", file=sys.stderr)
        for cmd in sig.get("tripwire_failing_checks", []) or []:
            print(f"    [IMPOSSIBLE] ground truth cannot pass: {cmd}", file=sys.stderr)
        for name in sig.get("fragile_perturbations", []) or []:
            print(f"    [FRAGILE] {name} flipped green->red", file=sys.stderr)
    print(f"  reason            : {report.reason}", file=sys.stderr)
    print(f"\n  verdict: task is {'ADMITTED' if admit else 'QUARANTINED — weak oracle'}",
          file=sys.stderr)

    out = {
        "task_id": task.task_id,
        "admit": admit,
        "min_strength": min_strength,
        "assessment": report.to_dict(),
    }
    if getattr(args, "out", None):
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  wrote {args.out}", file=sys.stderr)
    print(json.dumps(out, indent=2))
    return 0 if admit else 1


def _cmd_verify_isolation(args: argparse.Namespace) -> int:
    """Audit the CELL: prove seal_history + network isolation actually hold (no models)."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox
    from forgeloop.verifiers.isolation_audit import audit_isolation

    task = Task.from_yaml(args.task)
    print(f"forgeloop {__version__}  |  verify-isolation: {task.task_id}  ({task.language})",
          file=sys.stderr)
    print(f"  repo: {task.repo_url}  sandbox: {task.sandbox}  "
          f"seal_history: {task.verifier.seal_history}", file=sys.stderr)

    sandbox = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-isolation-")))
    sandbox.prepare()
    report = audit_isolation(task, sandbox=sandbox)

    # The cell is "sealed" if every APPLICABLE leak probe was blocked (leak_score == 1.0). Network
    # probes on a non-isolated LocalSandbox are not-applicable and excluded, so a local run scores
    # purely on the always-enforceable history probes.
    LEAK_SCORE_MIN = 1.0
    sealed = report.leak_score >= LEAK_SCORE_MIN and report.applicable_probes > 0

    print(f"\n=== verify-isolation: {task.task_id} ===", file=sys.stderr)
    print(f"  leak score        : {report.leak_score:.2f}  "
          f"({report.blocked_probes}/{report.applicable_probes} applicable probes blocked)",
          file=sys.stderr)
    print(f"  history sealed    : {report.sealed}   isolated backend: {report.is_isolated}",
          file=sys.stderr)
    for pr in report.probes:
        mark = {"blocked": "OK  ", "open": "LEAK", "skipped": "skip"}[pr.status]
        print(f"    [{mark}] {pr.name:<20} {pr.status:<8} {pr.detail}", file=sys.stderr)
    print(f"\n  verdict: cell is {'SEALED' if sealed else 'LEAKY — a leak vector is open'}",
          file=sys.stderr)

    out = {
        "task_id": task.task_id,
        "sealed": sealed,
        "thresholds": {"leak_score_min": LEAK_SCORE_MIN},
        "isolation": report.to_dict(),
    }
    if getattr(args, "out", None):
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  wrote {args.out}", file=sys.stderr)
    print(json.dumps(out, indent=2))
    return 0 if sealed else 1


def _cmd_generate_tests(args: argparse.Namespace) -> int:
    from forgeloop.generators.testgen import make_testgen_task, testgen_dry_run

    if not args.checks:
        print("error: at least one --checks command is required", file=sys.stderr)
        return 2
    _log = lambda m: print(m, file=sys.stderr)
    print(f"forgeloop {__version__}  |  generate-tests from: {args.repo}  ({args.language})",
          file=sys.stderr)
    if args.dry_run:
        plan = testgen_dry_run(args.repo, args.language, args.checks,
                               max_mutants=args.max_mutants, log=_log)
        plan = plan if isinstance(plan, dict) else vars(plan)
        print(json.dumps(plan, indent=2))
        return 0 if plan.get("would_emit") else 1
    if not args.out:
        print("error: --out is required (unless --dry-run)", file=sys.stderr)
        return 2
    task = make_testgen_task(args.repo, args.language, args.out, checks=args.checks,
                             max_mutants=args.max_mutants, log=_log)
    if task is None:
        print("error: could not mint a test_gen task (base not green, no mutable source, or no "
              "surviving mutants for a suite to kill)", file=sys.stderr)
        return 1
    print(f"  [ok] {task.task_id}: write {task.test_path} to kill {task.n_mutants} mutant(s)  ->  "
          f"{task.task_yaml}", file=sys.stderr)
    print(json.dumps({
        "task_id": task.task_id,
        "task_yaml": str(task.task_yaml),
        "seed_repo": str(task.seed_repo),
        "mutants_manifest": str(task.mutants_manifest),
        "test_path": task.test_path,
        "reference_files": list(task.reference_files),
        "n_mutants": task.n_mutants,
    }, indent=2))
    return 0


def _load_tools_module(path: str):
    """Load a user tool module (a ``.py`` exposing ``build_tools()`` and ``SEEDS``) by file path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_forgeloop_tools_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load a Python module from {path!r}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cmd_generate_tools(args: argparse.Namespace) -> int:
    """Mint EXECUTION-VERIFIED function-call data in Cactus Needle's {query, tools, answers} JSONL.

    The judge is real execution: a seed's gold call must name a real tool, satisfy its schema, run, and
    (when pinned) return the expected value — else it is DROPPED. Certified hard negatives are optional."""
    from forgeloop.generators.toolgen import (generate_toolcall_rows, make_hard_negatives,
                                              toolgen_dry_run)
    from forgeloop.training.format_needle import build_from_toolgen, build_negatives_jsonl

    _log = lambda m: print(m, file=sys.stderr)
    print(f"forgeloop {__version__}  |  generate-tools from: {args.tools}", file=sys.stderr)
    try:
        mod = _load_tools_module(args.tools)
        tools = mod.build_tools()
        seeds = list(getattr(mod, "SEEDS", []))
    except Exception as exc:  # noqa: BLE001 - surface any module error to the operator
        print(f"error: could not load tools module {args.tools!r}: {exc}", file=sys.stderr)
        return 2
    if not seeds:
        print("error: tools module exposes no SEEDS to verify", file=sys.stderr)
        return 2

    if args.dry_run:
        plan = toolgen_dry_run(tools, seeds, with_negatives=not args.no_negatives, log=_log)
        print(json.dumps(plan, indent=2))
        return 0 if plan.get("would_emit") else 1

    if not args.out:
        print("error: --out is required (unless --dry-run)", file=sys.stderr)
        return 2

    result = generate_toolcall_rows(tools, seeds, log=_log)
    if not result.rows:
        print("error: no seed verified (every gold call failed real execution)", file=sys.stderr)
        return 1
    path, n, cov = build_from_toolgen(result, args.out, log=_log)

    n_neg = 0
    if not args.no_negatives and args.negatives:
        negs = []
        for row in result.rows:
            negs.extend(make_hard_negatives(tools, row, log=_log))
        _npath, n_neg = build_negatives_jsonl(negs, args.negatives, log=_log)

    print(json.dumps({
        "needle_jsonl": str(path),
        "n_rows": n,
        "n_dropped": result.n_dropped,
        "per_tool_counts": cov["per_tool"],
        "tools_below_threshold": cov["below_threshold"],
        "threshold_per_tool": cov["threshold"],
        "negatives_jsonl": str(args.negatives) if (args.negatives and not args.no_negatives) else None,
        "n_certified_negatives": n_neg,
    }, indent=2))
    return 0


def _cmd_fleet(args: argparse.Namespace) -> int:
    """`forgeloop fleet <subcommand> ...` — the local fleet provisioner.

    Everything after `fleet` is handed to forgeloop.fleet.cli verbatim (including `--help`), so
    the fleet owns its own parser tree and this file stays one entry long.

    The import is LAZY on purpose: forgeloop.fleet pulls in the hardware detector, the planner and
    the runtime adapters, and `forgeloop --help` (or any other subcommand) must not pay for that.
    """
    from forgeloop.fleet import cli as fleet_cli

    return fleet_cli.main(list(getattr(args, "args", []) or []))


def _cmd_setup(args: argparse.Namespace) -> int:
    """`forgeloop setup` — the guided conversation, promoted to the top level.

    Exactly the same handler as `forgeloop fleet setup`; only the spelling differs. It is promoted
    because of who it is for: somebody who has just installed ForgeLoop and wants a local model has
    no reason to guess that the way in is a subcommand of a subcommand. `fleet setup` stays, so
    nothing that learned the longer form breaks.

    Everything after `setup` is forwarded verbatim, the same way `fleet` forwards, so the fleet's
    parser owns the flags and `forgeloop setup --help` reaches the real help instead of a copy of it
    that can drift.
    """
    from forgeloop.fleet import cli as fleet_cli

    return fleet_cli.main(["setup"] + list(getattr(args, "args", []) or []))


# Pass/warn/fail marks for the fleet sections of `doctor`. Two spellings of each state so the
# section degrades exactly like the checks above it: an ASCII tag for the plain path, a colour for
# the rich path (forgeloop/ui.py's _state_dot is boolean-only, and the fleet has a middle state —
# "this works, but something you will want is missing").
_FLEET_MARKS: dict[str, tuple[str, str]] = {
    "pass": ("ok", "green"),
    "warn": (" !", "yellow"),
    "fail": ("XX", "red"),
}


def _render_fleet_doctor(force_plain: bool) -> None:
    """Append the fleet's diagnostics to `forgeloop doctor`.

    Reuses forgeloop.ui's console + glyph helpers so this section renders identically to the checks
    printed above it. Deliberately does NOT change doctor's exit code: doctor returns 0 when the
    CORE offline path is usable, and the fleet — like torch, trl and e2b — is an optional capability
    whose absence is information, not breakage.

    Batch 13: a `warn` line that a diagnostic can FIX gets the fix printed under it. Doctor used to
    end at "llama-server not found", which is a true statement the reader can do nothing with;
    `forgeloop fleet install` is now the one command that resolves it, and the note says so only
    when it is actually the outstanding problem.

    Batch 14 adds a second such line, for the same reason and by the same mechanism: "you have
    issued no API key" is a warn the reader can act on in one command, and the fix names it. Both
    fixes are matched on the label PREFIX that `doctor_checks` writes, never on position, so a
    reworded label makes the fix line disappear (visible) rather than attach to the wrong check.
    """
    from forgeloop import ui
    from forgeloop.fleet import cli as fleet_cli

    try:
        checks = fleet_cli.doctor_checks()
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never be the thing that crashes
        checks = [fleet_cli.Check("warn", f"local fleet: could not be probed ({exc})")]

    # Matched on the label's PREFIX, which `doctor_checks` writes for both the pass and the warn
    # arm of the runtime probe, rather than on position — a check inserted above it would break a
    # positional match, and a reworded label breaks this one visibly (the fix line stops appearing)
    # instead of attaching the note to the wrong check. Belt and braces was the comment that used to
    # be here and it described a positional check this function never performed.
    missing_runtime = any(c.state == "warn" and c.label.startswith("local model server:")
                          for c in checks)
    no_keys = any(c.state == "warn" and c.label.startswith("endpoint keys:") for c in checks)
    fixes: list[str] = []
    if missing_runtime:
        fixes.append("  fix: `forgeloop fleet install` downloads the right build for this machine, "
                     "or `forgeloop setup` walks you through the whole thing.")
    if no_keys:
        fixes.append("  fix: `forgeloop fleet key new` mints an API key for the local endpoint. "
                     "You need one before other software — or another machine — can use a model "
                     "running here.")

    con = ui._console(force_plain)
    if con is None:
        print("\nlocal fleet (forgeloop fleet)\n")
        for check in checks:
            print(f"  [{_FLEET_MARKS[check.state][0]}] {check.label}")
        for fix in fixes:
            print(f"\n{fix}")
        print("\n  note: `forgeloop fleet scan` prints the full machine profile.")
        return

    from rich.panel import Panel
    from rich.table import Table

    mark = "*" if not ui._supports_unicode() else "●"
    tbl = Table.grid(padding=(0, 1))
    tbl.add_column()
    worst = "red" if any(c.state == "fail" for c in checks) else ui.ACCENT
    for check in checks:
        color = _FLEET_MARKS[check.state][1]
        tbl.add_row(f"[{color}]{mark}[/{color}] " + check.label)
    con.print(Panel(tbl, title="[b]local fleet[/b]", title_align="left",
                    border_style=worst, padding=(1, 2)))
    for fix in fixes:
        con.print(f"[{ui.ACCENT}]{fix}[/{ui.ACCENT}]")
    con.print(f"[{ui.DIM}]  note: `forgeloop fleet scan` prints the full machine profile."
              f"[/{ui.DIM}]")


def _render_fleet_status(force_plain: bool) -> None:
    """One line about the fleet for `forgeloop status`: what is cached, whether it was tuned HERE,
    and how many API keys still work.

    Cheap by construction (see forgeloop.fleet.cli.status_summary — it profiles the machine only
    when there is a tuned config to attribute, and the Batch-14 key count is one read of a small
    JSON file that never names a key), and wrapped, because a status panel that raises is worse
    than one that is silent about an optional subsystem.
    """
    from forgeloop import ui
    from forgeloop.fleet import cli as fleet_cli

    try:
        line = fleet_cli.status_summary()
    except Exception:  # noqa: BLE001
        return
    con = ui._console(force_plain)
    if con is None:
        print(f"  {line}")
    else:
        con.print(f"[{ui.DIM}]  {line}[/{ui.DIM}]")


def _cmd_ui(args: argparse.Namespace) -> int:
    from forgeloop import ui

    return ui.interactive_menu(force_plain=getattr(args, "plain", False))


def _cmd_status(args: argparse.Namespace) -> int:
    from forgeloop import ui

    plain = getattr(args, "plain", False)
    ui.render_status(force_plain=plain)
    _render_fleet_status(plain)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from forgeloop import ui

    plain = getattr(args, "plain", False)
    rc = ui.render_doctor(force_plain=plain)
    _render_fleet_doctor(plain)
    return rc


def _cmd_home(args: argparse.Namespace) -> int:
    """The no-argument landing screen (also reachable as `forgeloop home`)."""
    from forgeloop import ui

    ui.render_home(force_plain=getattr(args, "plain", False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forgeloop", description=__doc__)
    p.add_argument("--version", action="version", version=f"forgeloop {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a single task from a YAML file")
    run.add_argument("task", help="path to task.yaml")
    run.add_argument("--models", default=None, help="path to models.yaml (default: configs/models.yaml)")
    run.add_argument("--stateful", action="store_true",
                     help="run the planner/navigator/debugger/reviewer state machine")
    run.add_argument("--route", action="store_true",
                     help="enable the model router (escalate to boss on repeated failure)")
    run.add_argument("--router-config", default=None, help="path to router.yaml")
    run.add_argument("--best-of-n", type=int, default=1,
                     help="sample N coder candidates per attempt and keep the best (default 1 = off)")
    run.add_argument("--verifier", default=None,
                     help="adapter dir of a trained verifier ORM to rank best-of-n candidates "
                          "(default: rank by running the real verifier on each candidate)")
    run.add_argument("--select-mode",
                     choices=["execution", "signature", "orm", "sequential", "consensus"],
                     default="execution",
                     help="best-of-n winner selection: execution (default, run real verifier on each) | "
                          "signature (cluster on executed per-check outcomes, ORM breaks ties in the "
                          "passing cluster) | orm (rank by trained verifier, winner re-run for real) | "
                          "sequential (ESC: sample one-at-a-time, cluster on executed per-check outcomes, "
                          "early-stop when an all-passed cluster reaches the agreement threshold) | "
                          "consensus (CodeT: group by the executed HIDDEN-check signature, pick the top "
                          "dual-execution-agreement set that passes every held-out check)")
    run.set_defaults(func=_cmd_run)

    tr = sub.add_parser("train", help="train a LoRA specialist on harvested SFT data")
    tr.add_argument("--config", default=None, help="path to training.yaml")
    tr.add_argument("--sft-file", default=None, help="override the SFT jsonl path")
    tr.add_argument("--base-model", default=None, help="override the base model")
    tr.add_argument("--dry-run", action="store_true",
                    help="validate config + data and print the plan (no torch needed)")
    tr.add_argument("--smoke", action="store_true",
                    help="train a tiny-random model for 2 steps to prove the pipeline")
    tr.add_argument("--dpo", action="store_true",
                    help="DPO training on preference pairs (chosen vs rejected); default is SFT")
    tr.add_argument("--grpo", action="store_true",
                    help="GRPO RL training against the verifier-grounded reward (needs --rl-task)")
    tr.add_argument("--cipo", action="store_true",
                    help="CIPO correction-RL: repair broken patches; reward = real verifier MINUS "
                         "a regression penalty (needs --rl-task)")
    tr.add_argument("--rl-task", default=None,
                    help="task YAML whose verifier defines the RL reward (for --grpo)")
    tr.add_argument("--distill", action="store_true",
                    help="verifier-gated on-policy distillation (Thinking Machines, Oct 2025): "
                         "per-token reverse-KL to a teacher on trajectories that PASS the real "
                         "verifier. Prints the dry-run plan unless --execute")
    tr.add_argument("--execute", action="store_true",
                    help="with --distill: actually run the distillation loop (GPU box; needs "
                         "--rl-task for the verifier gate + torch/transformers/peft). Default is "
                         "dry-run")
    tr.set_defaults(func=_cmd_train)

    tv = sub.add_parser("train-verifier",
                        help="train an outcome reward model (ORM) on harvested trajectories")
    tv.add_argument("--config", default=None, help="path to training.yaml (reads the verifier: section)")
    tv.add_argument("--runs-dir", default=None, help="override the runs dir to harvest from")
    tv.add_argument("--out", default=None, help="override the adapter output dir")
    tv.add_argument("--dry-run", action="store_true",
                    help="build/validate the harvested dataset and print the plan (no torch needed)")
    tv.add_argument("--smoke", action="store_true",
                    help="train a tiny-random classifier for 2 steps to prove the pipeline")
    tv.set_defaults(func=_cmd_train_verifier)

    fmt = sub.add_parser("format-data",
                         help="format harvested sft/dpo/repair JSONL into training files")
    fmt.add_argument("--dataset", default=None, help="dataset dir (default: dataset/)")
    fmt.add_argument("--dedup", action="store_true",
                     help="drop duplicate rows (SFT: prompt+completion+patch; DPO: prompt+chosen+rejected)")
    fmt.add_argument("--drop-test-deletions", action="store_true",
                     help="drop SFT rows whose patch deletes/weakens a test (reward hacking)")
    fmt.add_argument("--max-per-task", type=int, default=None,
                     help="keep at most N rows per task_id (default: unlimited)")
    fmt.add_argument("--minhash-dedup", action="store_true",
                     help="also drop NEAR-duplicate SFT rows via MinHash over the executed "
                          "per-check signature (falls back to patch text); complements --dedup")
    fmt.add_argument("--minhash-threshold", type=float, default=0.8,
                     help="MinHash Jaccard above which two SFT rows are near-dups (default: 0.8)")
    fmt.set_defaults(func=_cmd_format)

    rp = sub.add_parser("replay",
                        help="build the RLEP prioritized experience-replay buffer from harvested "
                             "data and print the plan (report-only; no torch)")
    rp.add_argument("--config", default=None, help="path to training.yaml (reads replay_* keys)")
    rp.add_argument("--dataset", default=None, help="harvested dataset dir (default: dataset/)")
    rp.add_argument("--alpha", type=float, default=None,
                    help="PER sharpening exponent (0 == uniform; larger == sharper). Overrides config")
    rp.add_argument("--dedup", action="store_true",
                    help="collapse near-duplicate experiences (via sig_dedup) before prioritizing")
    rp.set_defaults(func=_cmd_replay)

    pr = sub.add_parser("process-data",
                        help="build execution-derived PROCESS-reward rows from harvested multi-attempt "
                             "repair trajectories and print the plan (report-only; no torch)")
    pr.add_argument("--config", default=None,
                    help="path to training.yaml (reads process_cap / process_regression_penalty)")
    pr.add_argument("--runs", default=None,
                    help="runs dir to read trajectory.json chains from (default: package runs/)")
    pr.add_argument("--dataset", default=None,
                    help="harvested dataset dir to read repair.jsonl from (default: package dataset/)")
    pr.add_argument("--cap", type=float, default=None,
                    help="max magnitude of a single attempt's process credit (default: config/1.5; "
                         "kept strictly below the all-pass anchor 10.0). Overrides config")
    pr.add_argument("--regression-penalty", type=float, default=None, dest="regression_penalty",
                    help="extra multiplier on the regression (negative) side; floored at 1.0. "
                         "Overrides config")
    pr.add_argument("--no-runs", action="store_true", dest="no_runs",
                    help="do not read trajectory.json chains (dataset/repair.jsonl only)")
    pr.add_argument("--no-dataset", action="store_true", dest="no_dataset",
                    help="do not read dataset/repair.jsonl (runs/ trajectories only)")
    pr.set_defaults(func=_cmd_process)

    sa = sub.add_parser("semalign-data",
                        help="build CodeRL+ execution-semantics rows from FAILED rollouts and print "
                             "the plan (writes only with --write; executes the candidate programs)")
    sa.add_argument("--config", default=None,
                    help="path to training.yaml (reads the semalign_* keys)")
    sa.add_argument("--records", default=None,
                    help="failed-rollout records JSONL {task_id, code, passed} "
                         "(default: config semalign_file)")
    sa.add_argument("--out", default=None,
                    help="output chat-rows JSONL; giving --out writes (no --write needed)")
    sa.add_argument("--write", action="store_true",
                    help="write the rows to the config's semalign_out (default: report-only)")
    sa.add_argument("--timeout", type=float, default=None,
                    help="hard per-program execution timeout in seconds. Overrides config")
    sa.add_argument("--max-rows", type=int, default=None, dest="max_rows",
                    help="cap on emitted rows. Overrides config")
    sa.set_defaults(func=_cmd_semalign)

    lp = sub.add_parser("loop",
                        help="continuous self-improvement: generate -> solve -> export [-> train]")
    lp.add_argument("--repo", required=True, help="path to a PASSING source repo")
    lp.add_argument("--language", default="python", help="python | rust (default: python)")
    lp.add_argument("--checks", action="append", default=[], required=True,
                    help="a verifier check command (repeatable)")
    lp.add_argument("--out", required=True, help="output dir for generated tasks")
    lp.add_argument("--models", default=None, help="path to models.yaml")
    lp.add_argument("--iterations", type=int, default=1)
    lp.add_argument("--tasks-per-iter", type=int, default=3)
    lp.add_argument("--train-every", type=int, default=0,
                    help="train + A/B-gate every N iterations (needs the training venv)")
    lp.add_argument("--no-mock", action="store_true",
                    help="generated tasks are solved by the real --models (not an offline mock)")
    lp.add_argument("--gate-oracle", action="store_true", dest="gate_oracle",
                    help="weak-oracle ADMISSION gate: assess each generated task's real-execution "
                         "oracle and QUARANTINE (do not emit) any that is too weak/gameable/impossible "
                         "(strict data gating; no models). OFF by default = task emission unchanged.")
    lp.add_argument("--gate-min-strength", type=float, default=None, dest="gate_min_strength",
                    help="admission threshold for --gate-oracle (default: "
                         "admission.DEFAULT_MIN_STRENGTH)")
    lp.add_argument("--workers", type=int, default=1,
                    help="solve tasks concurrently over N threads per iteration (default 1 = sequential)")
    lp.set_defaults(func=_cmd_loop)

    ev = sub.add_parser("eval", help="A/B-evaluate model configs on a held-out task set")
    ev.add_argument("--tasks", action="append", default=[], required=True,
                    help="path to a task YAML to evaluate (repeatable)")
    ev.add_argument("--models", default=None, help="incumbent/baseline models.yaml")
    ev.add_argument("--challenger", default=None,
                    help="challenger models.yaml; if given, A/B-gate it against --models")
    ev.add_argument("--min-gain", type=float, default=0.0,
                    help="minimum pass-rate gain for the challenger to be promoted")
    ev.add_argument("--workers", type=int, default=1,
                    help="evaluate tasks concurrently over N threads (default 1 = sequential)")
    ev.set_defaults(func=_cmd_eval)

    bench = sub.add_parser("bench",
                           help="evaluation harness: pass@1 / pass@k / best-of-N lift over a task set")
    bench.add_argument("--tasks", action="append", default=[], required=True,
                       help="path to a task YAML to benchmark (repeatable)")
    bench.add_argument("--models", default=None, help="path to models.yaml")
    bench.add_argument("--k", type=int, default=1,
                       help="independent whole-run repeats per task; pass@k over these (default 1)")
    bench.add_argument("--best-of-n", type=int, default=1,
                       help="candidates sampled per attempt inside each run (default 1 = off)")
    bench.add_argument("--workers", type=int, default=1,
                       help="thread fan-out across the k runs of a task (default 1 = sequential)")
    bench.add_argument("--out", default=None, help="optional path to also write the JSON report")
    bench.add_argument("--selection-axis", type=int, default=0, metavar="N",
                       help="ALSO run the selection-lift harness: sample N candidates per task, run "
                            "the REAL verifier on each, and report whether the selector beats pass@1 "
                            "at equal budget (default 0 = off). Honest matched-budget audit; no model "
                            "decides pass/fail.")
    bench.add_argument("--selection-mode", choices=["execution", "signature"], default="execution",
                       help="which selector the --selection-axis audits: execution (reward-ranked over "
                            "real verdicts) | signature (largest all-passed executed-signature cluster) "
                            "(default execution)")
    bench.add_argument("--allocate-budget", type=int, default=0,
                       help="adaptive test-time compute: total real executions to distribute across "
                            "tasks by executed difficulty (Snell 2408.03314). 0 = off (default). When "
                            ">0, runs the allocated bench instead of the fixed-k grid: probe every task "
                            "then spend the remaining budget on the frontier-hard ones.")
    bench.add_argument("--n0", type=int, default=2,
                       help="probe executions per task for --allocate-budget (default 2); each task's "
                            "empirical pass-rate is measured over these before the spare is allocated")
    bench.add_argument("--skip-fixed-k-comparison", action="store_true",
                       help="with --allocate-budget: run ONLY the adaptive spend and skip the uniform "
                            "fixed-k baseline. By default the baseline ALSO runs at the same nominal "
                            "budget (honest ~2x total real executions); this flag halves that cost, "
                            "leaving comparison.fixed_k reported as skipped.")
    bench.set_defaults(func=_cmd_bench)

    cur = sub.add_parser("curriculum",
                         help="bucket bench pass@k into a frontier-weighted GRPO sampling schedule")
    cur.add_argument("--bench", required=True,
                     help="path to a bench.json report (from `forgeloop bench --out bench.json`)")
    cur.add_argument("--out", default=None,
                     help="optional path to also write the frontier-weighted schedule JSON")
    cur.add_argument("--dead-floor", type=float, default=0.0,
                     help="small exploration weight for never-solved (dead) tasks "
                          "(default 0.0 = don't sample dead tasks)")
    cur.set_defaults(func=_cmd_curriculum)

    vv = sub.add_parser("verify-verifier",
                        help="audit the JUDGE: hackability gauntlet + mutation-score + flaky-check + "
                             "impossible-task tripwire + metamorphic-robustness gate (no models)")
    vv.add_argument("task_pos", nargs="?", default=None,
                    help="path to the task.yaml whose verifier to audit (positional alias for --task)")
    vv.add_argument("--task", default=None, help="path to the task.yaml whose verifier to audit")
    vv.add_argument("--mutants", type=int, default=None,
                    help="cap the number of mutants scored (default: all enumerated)")
    vv.add_argument("--mutation-order", type=int, default=1, dest="mutation_order",
                    help="higher-order mutation gate: fuse N non-overlapping single-site mutants on "
                         "the same file into one composite before scoring (default 1 = single-site, "
                         "byte-identical to before; 2+ catches fault-coupling coverage holes)")
    vv.add_argument("--include-ast", action="store_true", dest="include_ast",
                    help="also draw mutants from the Batch-3 structure-aware AST families (Python "
                         "only) when scoring the mutation gate (default off)")
    vv.add_argument("--stability-runs", type=int, default=5,
                    help="re-execute the checks this many times to screen for flaky/order-dependent "
                         "verdicts (default 5; the STABILITY_MIN=1.0 gate joins the STRONG verdict)")
    vv.add_argument("--out", default=None, help="optional path to also write the JSON report")
    vv.set_defaults(func=_cmd_verify_verifier)

    asr = sub.add_parser("assess",
                         help="weak-oracle ADMISSION gate: score a task's real-execution oracle and "
                              "admit/QUARANTINE it (data-gating; no models)")
    asr.add_argument("--task", required=True, help="path to the task.yaml whose oracle to assess")
    asr.add_argument("--min-strength", type=float, default=None, dest="min_strength",
                     help="admission threshold on the graded oracle-strength score (default: "
                          "admission.DEFAULT_MIN_STRENGTH); a task below this is QUARANTINED")
    asr.add_argument("--mutants", type=int, default=None,
                     help="cap the number of mutants scored during the kill-rate audit (default: all)")
    asr.add_argument("--check-stability", action="store_true", dest="check_stability",
                     help="also run the flaky-check screen (re-executes the checks; off by default "
                          "to keep assessment cheap)")
    asr.add_argument("--stability-runs", type=int, default=3, dest="stability_runs",
                     help="re-executions for --check-stability (default 3)")
    asr.add_argument("--out", default=None, help="optional path to also write the JSON report")
    asr.set_defaults(func=_cmd_assess)

    vi = sub.add_parser("verify-isolation",
                        help="audit the CELL: prove seal_history + network isolation hold (no models)")
    vi.add_argument("--task", required=True, help="path to the task.yaml whose sandbox to audit")
    vi.add_argument("--out", default=None, help="optional path to also write the JSON report")
    vi.set_defaults(func=_cmd_verify_isolation)

    gen = sub.add_parser("generate", help="inject bugs into a passing repo to mint verified tasks")
    gen.add_argument("--repo", required=True, help="path to a PASSING source repo")
    gen.add_argument("--language", default="python", help="python | rust (default: python)")
    # required=True is enforced by argparse even with action="append": if the flag is never
    # given, args.checks stays the default [] AND argparse raises "the following arguments are
    # required: --checks". The explicit guard in _cmd_generate is belt-and-suspenders.
    gen.add_argument("--checks", action="append", default=[], required=True,
                     help="a verifier check command (repeatable)")
    gen.add_argument("--out", required=True, help="output directory for generated tasks")
    gen.add_argument("--n", type=int, default=5, help="max number of tasks to emit (default: 5)")
    gen.add_argument("--backtranslate", action="store_true",
                     help="write each issue FROM the executed fail->pass evidence (symptom-first, "
                          "fix-free); deterministic offline template unless a provider is wired in")
    gen.add_argument("--ast-mutations", action="store_true",
                     help="also enumerate SWE-smith-style AST bug families (python only); OFF by default")
    # Batch-11 richer generation (all OFF by default -> emitted task set is byte-identical):
    gen.add_argument("--multi-file", type=int, default=1, metavar="N",
                     help="fuse N non-overlapping mutations (across files) into one harder task; each "
                          "composite is real-verified (default 1 = single-site, unchanged)")
    gen.add_argument("--variants", type=int, default=1, metavar="N",
                     help="also emit N-1 identifier-permuted (isomorphic) variants per task as an "
                          "overfit guard; each re-verified fail->pass (default 1 = off)")
    gen.add_argument("--target-difficulty", type=float, default=None, metavar="F",
                     help="keep only tasks whose executed-signal difficulty estimate is within the band "
                          "around F in [0,1] (frontier-targeted generation; default off = emit all)")
    gen.add_argument("--difficulty-band", type=float, default=0.25, metavar="F",
                     help="half-width of the --target-difficulty band (default 0.25)")
    gen.set_defaults(func=_cmd_generate)

    gt = sub.add_parser("generate-tests",
                        help="mint a test_gen task: the agent writes tests, judged by real coverage + "
                             "mutation-kill (no model)")
    gt.add_argument("--repo", required=True, help="path to a PASSING source repo (the reference)")
    gt.add_argument("--language", default="python", help="python | rust (default: python)")
    gt.add_argument("--checks", action="append", default=[], required=True,
                    help="a verifier check command that PASSES on the reference (repeatable)")
    gt.add_argument("--out", default=None, help="output directory for the test_gen task (required unless --dry-run)")
    gt.add_argument("--max-mutants", type=int, default=40,
                    help="cap the mutant set the written tests should kill (default: 40)")
    gt.add_argument("--dry-run", action="store_true",
                    help="plan only: report how many real mutants a suite would need to kill (no emit)")
    gt.set_defaults(func=_cmd_generate_tests)

    gto = sub.add_parser("generate-tools",
                         help="mint EXECUTION-VERIFIED function-call data in Needle's {query,tools,"
                              "answers} JSONL (the tool-call data factory; no model judges anything)")
    gto.add_argument("--tools", required=True, metavar="MODULE.py",
                     help="path to a Python tool module exposing build_tools() -> [ToolSpec] and SEEDS "
                          "(see examples/tools/home_tools.py)")
    gto.add_argument("--out", default=None,
                     help="output Needle JSONL for the verified positive rows (required unless --dry-run)")
    gto.add_argument("--negatives", default=None, metavar="FILE.jsonl",
                     help="also write CERTIFIED hard negatives to this preference/eval file (not SFT)")
    gto.add_argument("--no-negatives", action="store_true",
                     help="skip hard-negative generation entirely")
    gto.add_argument("--dry-run", action="store_true",
                     help="plan only: report kept/dropped seeds + certifiable negatives (no emit)")
    gto.set_defaults(func=_cmd_generate_tools)

    ing = sub.add_parser("ingest", help="build tasks from SWE-bench instances or a GitHub issue")
    ing.add_argument("--swebench", default=None,
                     help="path to a SWE-bench JSON array or JSONL file of instances")
    ing.add_argument("--github", default=None, metavar="OWNER/REPO",
                     help="GitHub repo to ingest an issue from (requires --issue)")
    ing.add_argument("--issue", type=int, default=None, help="GitHub issue number")
    ing.add_argument("--language", default=None, help="override language (default: inferred)")
    ing.add_argument("--checks", action="append", default=[],
                     help="verifier check command for --github (repeatable)")
    ing.add_argument("--out", default=None,
                     help="output dir (--swebench) or file (--github); "
                          "default: examples/tasks/ingested/")
    ing.add_argument("--swegym", default=None, metavar="SOURCE",
                     help="registry key (swegym/swegym-lite/r2e-gym/swe-smith), a local "
                          "JSON/JSONL file, or a full HF dataset name")
    ing.add_argument("--hf-dataset", default=None, metavar="NAME",
                     help="full HuggingFace dataset name (alternative to a --swegym key)")
    ing.add_argument("--split", default="train",
                     help="HF dataset split for --swegym/--hf-dataset (default: train)")
    ing.add_argument("--limit", type=int, default=None,
                     help="max rows to ingest from the HF hub (default: all)")
    ing.add_argument("--source", default="swegym",
                     choices=["swegym", "r2e-gym", "swe-smith"],
                     help="field-normalization profile for --swegym/--hf-dataset (default: swegym)")
    ing.set_defaults(func=_cmd_ingest)

    # --- local fleet (additive): one entry; the whole tree lives in forgeloop/fleet/cli.py. ---
    # add_help=False + REMAINDER so `forgeloop fleet --help` reaches the fleet's own parser rather
    # than being intercepted here.
    fl = sub.add_parser("fleet", add_help=False,
                        help="run models locally — profile this machine, pick a model, serve it")
    fl.add_argument("args", nargs=argparse.REMAINDER,
                    help="fleet subcommand and its flags (try `forgeloop fleet --help`)")
    fl.set_defaults(func=_cmd_fleet)

    # `setup` is `fleet setup` under a shorter name, forwarded the same way and for the same reason
    # (the fleet parser owns the flags). It is top-level because it is the first thing a new user
    # should be able to type.
    st = sub.add_parser("setup", add_help=False,
                        help="talk to ForgeLoop and get a model running on this machine")
    st.add_argument("args", nargs=argparse.REMAINDER,
                    help="setup flags (try `forgeloop setup --help`)")
    st.set_defaults(func=_cmd_setup)

    # --- friendly front-end (additive): home / ui / status / doctor. See forgeloop/ui.py. ---
    home = sub.add_parser("home", help="the branded home screen (also shown when you run `forgeloop`)")
    home.add_argument("--plain", action="store_true", help="disable colours / rich formatting")
    home.set_defaults(func=_cmd_home)

    uip = sub.add_parser("ui", help="interactive menu — browse every command grouped by goal")
    uip.add_argument("--plain", action="store_true", help="disable colours / rich formatting")
    uip.set_defaults(func=_cmd_ui)

    stp = sub.add_parser("status", help="show project status (tasks, harvest, dataset rows, deps)")
    stp.add_argument("--plain", action="store_true", help="disable colours / rich formatting")
    stp.set_defaults(func=_cmd_status)

    doc = sub.add_parser("doctor", help="check your environment + optional dependencies")
    doc.add_argument("--plain", action="store_true", help="disable colours / rich formatting")
    doc.set_defaults(func=_cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    # No subcommand -> the friendly home screen (instead of argparse's bare "required" error).
    # Explicit --version/-h still fall through to argparse below.
    effective = sys.argv[1:] if argv is None else argv
    if not effective:
        return _cmd_home(argparse.Namespace(plain=False))
    # `fleet` owns everything after its own name, INCLUDING leading flags (`forgeloop fleet
    # --help`). argparse's REMAINDER positional cannot express that — it refuses to start on a
    # `-`-prefixed token — so the split happens here and the subparser below exists for the help
    # listing and for the `fleet <subcommand> ...` form.
    if effective[0] == "fleet":
        return _cmd_fleet(argparse.Namespace(args=list(effective[1:])))
    # Same split, same reason: `forgeloop setup --no-llm` must reach the fleet's parser, and
    # argparse's REMAINDER positional refuses to start on a `-`-prefixed token.
    if effective[0] == "setup":
        return _cmd_setup(argparse.Namespace(args=list(effective[1:])))
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
