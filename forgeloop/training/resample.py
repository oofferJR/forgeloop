"""DAPO dynamic sampling (Batch-9 Upgrade 3) — the RESAMPLING POLICY over advantage-collapsed groups.

**reward = reality** is untouched here: this module never *scores* correctness. Batch-6 shipped the
DETECTION (``dapo.is_degenerate_group``: a GRPO group whose G candidates all earn ~the same reward
yields ~zero mean-centered advantage -> a wasted, signal-less update). This module adds the POLICY on
top of that detection: given a batch of GRPO groups and their reward vectors, produce a bounded
RESAMPLING PLAN — which degenerate prompts to re-draw, and a capped budget — so the trainer spends its
next samples on prompts where the advantage signal is non-zero (DAPO §"Dynamic Sampling", arxiv
2503.14476).

This is the CPU-buildable half of dynamic sampling, mirroring how Batch-6's ``dynamic_sampling`` guard
stayed REPORT-ONLY: on the CPU dev box (``trl 0.12.2``, no ``GRPOTrainer``) we cannot actually re-draw
inside the trainer, so we produce the plan (a report the logger emits) plus the ``trl>=0.14``
GRPOConfig passthrough knobs. The GPU-box trainer consumes the kwargs and executes the re-sampling
loop. With ``cfg.dynamic_resample`` off, ``train_grpo`` never calls this and the reward vector is
byte-identical to today.

Design invariants (mirroring the whole batch's anchoring discipline):
  * **Reuse detection, never duplicate it.** ``degenerate_group_indices`` lazily imports and calls
    ``dapo.is_degenerate_group`` so the collapse definition lives in exactly one place.
  * **Bounded budget.** ``resample_plan`` never schedules the WHOLE batch for re-draw — the resample
    set is capped at ``floor(max_resample_frac * n_groups)`` (``max_resample_frac`` in [0, 1]). A
    fully-collapsed batch still keeps at least ``n - budget`` groups. This bounds the wasted-sample
    blast radius exactly like ``max_resample_frac`` on a real DAPO trainer.
  * **Deterministic ordering.** Indices are emitted in ascending order, so the plan is reproducible
    and diff-stable in logs/tests — no set iteration, no RNG.
  * **Never crashes; empty -> a valid empty plan.** An empty batch yields a well-formed plan with
    ``degenerate_fraction == 0.0`` and no division by zero.

PURE stdlib — imports nothing beyond the standard library at import time (no torch/numpy; the lazy
``dapo`` import is itself pure stdlib). Loads and tests with zero ML deps.
"""
from __future__ import annotations

from typing import Dict, List, Sequence


def degenerate_group_indices(group_rewards: Sequence[Sequence[float]],
                             eps: float = 1e-6) -> List[int]:
    """Ascending indices of the groups in ``group_rewards`` that are advantage-collapsed.

    ``group_rewards`` is a batch: each element is one GRPO group's reward vector (the per-candidate
    scalars the verifier produced for that prompt). A group is collapsed exactly when
    ``dapo.is_degenerate_group`` flags it (all candidates within ``eps`` -> ~zero mean-centered
    advantage). We LAZILY import ``dapo`` so the collapse definition is reused, never re-implemented
    here (single source of truth), while keeping this module's *import* pure stdlib.

    Returns a NEW list in ascending index order (deterministic). Empty batch -> ``[]``. Pure; no
    side effects, never raises on normal numeric input."""
    from forgeloop.training.dapo import is_degenerate_group  # lazy: reuse detection, keep import pure

    return [i for i, g in enumerate(group_rewards) if is_degenerate_group(g, eps)]


def resample_plan(group_rewards: Sequence[Sequence[float]],
                  max_resample_frac: float = 0.5,
                  eps: float = 1e-6) -> Dict:
    """Produce a BOUNDED resampling plan over a batch of GRPO groups (DAPO dynamic sampling).

    Given ``group_rewards`` (a batch; each element one group's per-candidate reward vector), decide
    which degenerate prompts to re-draw so the next samples land where the advantage signal is
    non-zero — without ever re-drawing the whole batch.

    Returns a dict::

        {
          "n_groups": <int>,                    # batch size
          "degenerate": [ascending indices],    # every advantage-collapsed group
          "resample": [ascending indices],      # the SUBSET actually scheduled to re-draw (capped)
          "keep":      [ascending indices],     # every other group (kept as-is)
          "degenerate_fraction": <float in [0,1]>,   # |degenerate| / n_groups (0.0 when empty)
          "budget": <int>,                      # floor(max_resample_frac * n_groups) — the cap
        }

    Semantics / invariants:
      * ``resample`` is the first ``budget`` degenerate indices (ascending), where
        ``budget = floor(clamp(max_resample_frac, 0, 1) * n_groups)``. So the resample set is a
        SUBSET of ``degenerate`` and its size never exceeds ``budget`` — even when EVERY group is
        collapsed, at least ``n_groups - budget`` groups are kept (never the whole batch, as long as
        ``max_resample_frac < 1``).
      * ``keep`` == every index NOT in ``resample`` (so ``resample`` and ``keep`` partition the batch;
        their union is ``range(n_groups)`` and they are disjoint). A degenerate group that didn't fit
        under the budget lands in ``keep`` (it is simply not re-drawn this round).
      * Deterministic: all index lists are ascending; no RNG, no set-iteration order.
      * Empty batch -> a valid empty plan (all lists empty, ``degenerate_fraction`` 0.0, ``budget``
        0). No division by zero.

    Report-only on the CPU box (``train_grpo`` LOGS this plan); the ``trl>=0.14`` GPU-box trainer
    consumes the dynamic-sampling kwargs and executes the actual re-draw. Never mutates rewards; the
    reward = reality contract is untouched."""
    groups = list(group_rewards)
    n = len(groups)

    # Clamp the fraction into [0, 1] defensively so a mis-specified config can neither request a
    # negative budget nor exceed the whole batch.
    frac = float(max_resample_frac)
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0

    if n == 0:
        # Valid empty plan — no groups, nothing collapsed, no div-by-zero.
        return {
            "n_groups": 0,
            "degenerate": [],
            "resample": [],
            "keep": [],
            "degenerate_fraction": 0.0,
            "budget": 0,
        }

    degenerate = degenerate_group_indices(groups, eps)
    # floor via int() on a non-negative product — the resample cap. floor(frac * n) is < n whenever
    # frac < 1, so a bounded fraction can never schedule the entire batch.
    budget = int(frac * n)
    if budget < 0:
        budget = 0
    if budget > n:
        budget = n

    # Schedule the first `budget` degenerate groups (ascending) to re-draw; the rest are kept.
    resample = degenerate[:budget]
    resample_set = set(resample)
    keep = [i for i in range(n) if i not in resample_set]

    return {
        "n_groups": n,
        "degenerate": degenerate,
        "resample": resample,
        "keep": keep,
        "degenerate_fraction": len(degenerate) / n,
        "budget": budget,
    }


# --- DAPO dynamic-sampling GRPOConfig passthrough knobs -------------------------------------------
#
# Map ForgeLoop TrainConfig field names -> GRPOConfig kwarg names for the trl>=0.14 dynamic-sampling
# hooks, mirroring dapo._GRPO_PASSTHROUGH / compact_filter._GRPO_PASSTHROUGH. Only fields SET
# (non-None on cfg) are forwarded; everything defaults to None on TrainConfig so an unset knob is
# never sent. Downstream, train_grpo runs the merged kwargs through _supported(GRPOConfig.__init__,
# ...) so a knob the installed trl's GRPOConfig doesn't define is silently DROPPED (no behavior change
# on old trl — the CPU-pinned trl 0.12.2 has no GRPOConfig at all, so every one of these is dropped).
#
# GRPOConfig kwarg names below track trl's dynamic-sampling / DAPO surface. trl's GRPO implements
# DAPO-style dynamic sampling by OVERSAMPLING and retrying prompts whose group std is ~0:
#   * num_generations           — the group size G (a wider group is more likely to break a tie; a
#                                 DAPO dynamic-sampling run typically bumps G). Passthrough only when
#                                 the operator sets `dynamic_num_generations` (leaves the base
#                                 cfg.num_generations, used to size the batch, untouched).
#   * generation_batch_size     — how many prompts trl samples per generation round; DAPO oversamples
#                                 here so degenerate groups can be replaced within the round.
#   * num_iterations            — trl's per-batch optimization / resample iteration count (μ); a knob
#                                 the resample loop uses on newer trl.
# If a future trl exposes a first-class max-resample / dynamic-sampling flag, add its GRPOConfig name
# here (defaulting None on TrainConfig) — strictly additive, dropped by _supported on anything older.
_DYNAMIC_SAMPLING_PASSTHROUGH = (
    ("dynamic_num_generations", "num_generations"),        # GRPOConfig.num_generations (group size G)
    ("dynamic_generation_batch_size", "generation_batch_size"),  # GRPOConfig.generation_batch_size
    ("dynamic_num_iterations", "num_iterations"),          # GRPOConfig.num_iterations (resample μ)
)


def dapo_dynamic_sampling_kwargs(cfg) -> dict:
    """Collect the SET DAPO dynamic-sampling passthrough knobs from ``cfg``, keyed by GRPOConfig names.

    Reads each dynamic-sampling attribute off ``cfg`` (a TrainConfig); includes it under its
    GRPOConfig kwarg name only when present and non-None. Returns ``{}`` when none are set. The result
    is merged into the GRPOConfig kwargs by ``train_grpo`` and then filtered by ``_supported``, so on a
    trl too old to know a given knob it is silently ignored — strictly additive, no default-behavior
    change. Mirrors ``dapo.dapo_grpo_kwargs`` / ``compact_filter.deepswe_grpo_kwargs`` so the
    passthrough sets compose cleanly (dynamic-sampling values applied last win on any key overlap)."""
    out: dict = {}
    for cfg_name, grpo_name in _DYNAMIC_SAMPLING_PASSTHROUGH:
        val = getattr(cfg, cfg_name, None)
        if val is not None:
            out[grpo_name] = val
    return out
