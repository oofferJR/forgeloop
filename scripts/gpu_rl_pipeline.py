#!/usr/bin/env python
"""Turnkey ForgeLoop GPU RL pipeline: data prep -> audit the judge -> GRPO -> gate.

Runs the ordered steps of docs/GPU_RUNBOOK.md via the `forgeloop` CLI. **DRY-RUN BY DEFAULT** — it
prints the exact command for every step and validates the torch-free ones (doctor, the GRPO
`--dry-run` plan) WITHOUT touching a GPU or mutating anything. Pass `--execute` on the GPU box to run
the whole thing for real.

    python scripts/gpu_rl_pipeline.py --rl-task <task>.yaml --config configs/training.24gb.full.yaml
    python scripts/gpu_rl_pipeline.py --rl-task <task>.yaml --config configs/training.24gb.full.yaml --execute
    # Windows GPU box (torch-first shim):
    python scripts/gpu_rl_pipeline.py --rl-task <task>.yaml --python "python scripts/forgeloop_ml.py"

Pure stdlib (argparse + subprocess). No torch, no forgeloop imports at module load — it only shells
out to the CLI, so it plans anywhere and executes wherever `forgeloop` (+ a GPU) is installed.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class Step:
    label: str
    args: list[str]                       # CLI args AFTER the `forgeloop` prefix
    mutating: bool = True                 # writes files / trains -> only run in --execute
    dry_variant: list[str] = field(default_factory=list)  # a torch-free validation form for dry-run
    optional: bool = False                # skip silently if its precondition (e.g. --held-out) is absent


def _plan(a: argparse.Namespace) -> list[Step]:
    steps: list[Step] = [
        Step("env check", ["doctor"], mutating=False),
        Step("format SFT/DPO data", ["format-data", "--dedup"]),
        Step("process credit (repair chains)", ["process-data"]),
        Step("prioritized replay buffer", ["replay", "--alpha", str(a.replay_alpha)]),
    ]
    if a.rl_task:
        steps.append(Step("audit the judge", ["verify-verifier", "--task", a.rl_task], mutating=False))
        grpo = ["train", ("--cipo" if a.cipo else "--grpo"), "--rl-task", a.rl_task]
        if a.config:
            grpo += ["--config", a.config]
        steps.append(Step("GRPO/CIPO train", grpo, dry_variant=grpo + ["--dry-run"]))
    if a.held_out:
        steps.append(Step("held-out bench", ["bench", "--tasks", a.held_out, "--k", str(a.k)],
                          mutating=False, optional=True))
        if a.challenger:
            steps.append(Step("A/B promote gate",
                              ["eval", "--tasks", a.held_out, "--challenger", a.challenger,
                               "--min-gain", str(a.min_gain)], mutating=False, optional=True))
    return steps


def _run(cmd: list[str], log) -> int:
    log("  $ " + " ".join(shlex.quote(c) for c in cmd))
    try:
        return subprocess.run(cmd).returncode
    except FileNotFoundError as exc:
        log(f"  ! could not launch ({exc}); is `forgeloop` / your --python on PATH?")
        return 127


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rl-task", default=None, help="task YAML whose verifier defines the RL reward")
    p.add_argument("--config", default="configs/training.24gb.full.yaml", help="training config")
    p.add_argument("--cipo", action="store_true", help="run CIPO correction-RL instead of GRPO")
    p.add_argument("--held-out", default=None, help="held-out task YAML for bench/eval gating")
    p.add_argument("--challenger", default=None, help="challenger models.yaml for the A/B gate")
    p.add_argument("--k", type=int, default=5, help="pass@k for the held-out bench (default 5)")
    p.add_argument("--min-gain", type=float, default=0.0, help="A/B promote threshold")
    p.add_argument("--replay-alpha", type=float, default=1.0, help="replay priority sharpness")
    p.add_argument("--python", default=None,
                   help="command that invokes the forgeloop CLI (default: `python -m forgeloop.cli`; "
                        "on a Windows GPU box use \"python scripts/forgeloop_ml.py\")")
    p.add_argument("--execute", action="store_true",
                   help="actually RUN every step (needs a GPU for training). Default: dry-run + validate.")
    p.add_argument("--keep-going", action="store_true", help="do not stop on the first failing step")
    a = p.parse_args(argv)

    prefix = shlex.split(a.python) if a.python else [sys.executable, "-m", "forgeloop.cli"]
    log = print
    steps = _plan(a)

    mode = "EXECUTE" if a.execute else "DRY-RUN (plan + validate only; use --execute on the GPU box)"
    log(f"ForgeLoop GPU RL pipeline  |  {mode}  |  {len(steps)} step(s)")
    log("see docs/GPU_RUNBOOK.md for what each step does and how the reward is anchored\n")

    failures = 0
    for i, s in enumerate(steps, 1):
        log(f"[{i}/{len(steps)}] {s.label}")
        if a.execute:
            rc = _run(prefix + s.args, log)
        elif s.dry_variant:
            log("  (dry-run: validating with the torch-free plan)")
            rc = _run(prefix + s.dry_variant, log)
        elif not s.mutating:
            rc = _run(prefix + s.args, log)  # doctor / audit / bench are read-only, safe to actually run
        else:
            log("  (dry-run: would run - mutating step skipped)")
            log("  $ " + " ".join(shlex.quote(c) for c in (prefix + s.args)))
            rc = 0
        if rc != 0:
            failures += 1
            log(f"  -> step FAILED (exit {rc})")
            if not a.keep_going and not s.optional:
                log("\nstopping (use --keep-going to continue). Fix the above and re-run.")
                return rc
        log("")

    log(f"done - {len(steps) - failures}/{len(steps)} step(s) ok"
        + ("" if a.execute else "  [dry-run: nothing was trained or written]"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
