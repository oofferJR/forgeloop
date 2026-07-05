"""The continuous self-improvement loop — the whole gym in one driver.

    for each iteration:
        generate tasks (bug injection over a passing repo)
        solve them (the agent loop) -> trajectories + dataset rows are harvested
        every `train_every` iterations:
            format harvested data -> train a LoRA challenger
            A/B-eval challenger vs incumbent on a held-out set
            promote the challenger in the model registry ONLY if it wins

The generate/solve/harvest cycle is pure orchestration (no torch). The optional train+gate step
requires the training venv (torch/peft/trl); it is skipped unless `train_every > 0`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from forgeloop.generators.generator import generate_tasks
from forgeloop.loop import run_task
from forgeloop.schemas.task import Task


def continuous_loop(
    repo_path: str,
    language: str,
    checks: list[str],
    out_dir: str | Path,
    models_cfg: Optional[Path] = None,
    iterations: int = 1,
    tasks_per_iter: int = 3,
    train_every: int = 0,
    workers: int = 1,
    emit_mock: bool = True,
    gate_oracle: bool = False,
    gate_min_strength: Optional[float] = None,
    held_out: Optional[list] = None,
    challenger_models_cfg: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    log=print,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"iterations": 0, "generated": 0, "solved": 0,
               "trained": 0, "promotions": 0, "gates": []}

    for it in range(iterations):
        log(f"=== iteration {it + 1}/{iterations} ===")
        gen = generate_tasks(repo_path, language, checks, out_dir / f"iter{it}",
                             n=tasks_per_iter, emit_mock=emit_mock,
                             gate_oracle=gate_oracle, gate_min_strength=gate_min_strength,
                             log=lambda m: None)
        summary["generated"] += len(gen)
        log(f"  generated {len(gen)} task(s)")

        if workers > 1:
            from forgeloop.parallel import solve_tasks

            tasks = [Task.from_yaml(gt.task_yaml) for gt in gen]
            results = solve_tasks(tasks, models_cfg=models_cfg, workers=workers,
                                  run_dir_root=out_dir / f"iter{it}" / "runs",
                                  log=lambda m: None)
            for _traj, report in results:
                if report["status"] in ("passed", "failed_then_passed"):
                    summary["solved"] += 1
        else:
            for gt in gen:
                _traj, report = run_task(Task.from_yaml(gt.task_yaml),
                                         models_cfg=models_cfg, log=lambda m: None)
                if report["status"] in ("passed", "failed_then_passed"):
                    summary["solved"] += 1
        log(f"  solved {summary['solved']}/{summary['generated']} so far")

        if train_every and (it + 1) % train_every == 0:
            gate = _train_eval_promote(models_cfg, held_out, challenger_models_cfg,
                                       registry_path, it, log)
            summary["trained"] += 1
            if gate:
                summary["gates"].append(gate)
                if gate.get("promote"):
                    summary["promotions"] += 1

        summary["iterations"] += 1

    return summary


def _train_eval_promote(incumbent_cfg, held_out, challenger_cfg, registry_path,
                        it: int, log) -> Optional[dict]:
    """Format -> train a LoRA -> A/B-eval -> promote if it wins. Needs the training venv."""
    from forgeloop.training.format import build_sft
    from forgeloop.training.train_lora import TrainConfig, train

    log("  formatting harvested data + training a LoRA challenger ...")
    build_sft()
    adapter = train(TrainConfig(), smoke=False, log=log)
    log(f"  trained adapter -> {adapter}")

    if not (held_out and challenger_cfg):
        log("  (no held_out + challenger cfg -> skipping auto-gate; eval/promote manually)")
        return None

    from forgeloop.training.eval_gate import ab_gate, evaluate
    from forgeloop.training.model_registry import ModelRegistry

    incumbent = evaluate(held_out, incumbent_cfg, log=lambda m: None)
    challenger = evaluate(held_out, challenger_cfg, log=lambda m: None)
    gate = ab_gate(challenger, incumbent)
    log(f"  A/B gate: {gate['reason']} -> promote={gate['promote']}")

    if gate["promote"]:
        reg = ModelRegistry.load(registry_path)
        reg.register("coder", f"v{it + 1}", provider_spec={"adapter": str(adapter)},
                     metrics=gate["challenger"])
        reg.promote("coder", f"v{it + 1}")
        reg.save(registry_path)
        log(f"  promoted coder:v{it + 1}")
    return gate
