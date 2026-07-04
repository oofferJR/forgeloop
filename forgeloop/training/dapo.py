"""DAPO shaping (arxiv 2503.14476) — SOFT-OVERLONG length penalty + DYNAMIC-SAMPLING guard.

**reward = reality** is untouched here: this module never *scores* correctness. It only SHAPES the
GRPO signal derived from what actually executed — (a) a bounded length penalty that gently discourages
rambling BEFORE truncation, and (b) a detector for advantage-collapsed groups (every candidate ~tied)
that the GPU-box trainer can resample. No model scores/gates/decides anything.

This is the Batch-2/DAPO sibling of ``compact_filter`` (Batch-3, DeepSWE) and mirrors its shape:
pure-stdlib, a ``*_penalty`` / ``apply_*`` pair over the reward vector, and a ``dapo_grpo_kwargs``
passthrough dropped by ``_supported`` on old trl. The two compose: compact filtering MASKS a
give-up that was already truncated (neutralizes it to ~0 advantage); soft-overlong applies a graded
penalty as a completion APPROACHES the budget, before it is cut. Use both.

(a) Soft overlong penalty
-------------------------
DAPO's "Overlong Reward Shaping": instead of a hard cut at ``max_completion_length``, apply a GRADED
penalty over an "overlong cache" window of width ``cache_len`` that ends at the budget. Let
``max`` = ``max_completion_length`` (a TOKEN budget) and ``L`` = the completion's char-proxy length
(same convention as ``compact_filter``: >= 1 char per token, so char length is a conservative lower
bound on token count). The penalty ``p(L)`` in [0, 1] is::

        window_start = max - cache_len
        p(L) = 0.0                              for  L <= window_start          (comfortably short)
        p(L) = (L - window_start) / cache_len   for  window_start < L < max      (ramps LINEARLY 0->1)
        p(L) = 1.0                              for  L >= max                     (at/over budget)

i.e. 0 below the window, a straight line up to 1 across the cache window, saturating at 1 at/beyond
the budget. ``cache_len <= 0`` or ``max <= 0`` -> 0.0 (the penalty is inert). It is a BOUNDED reward
term subtracted with a small ``weight``; it can never flip a correct patch below an incorrect one
(the integrator anchors ``soft_overlong_weight`` strictly below the all_pass/minimal bonus, mirroring
reward_dense.combine), exactly like compact_filter's mask.

(b) Dynamic sampling / advantage-collapse guard
------------------------------------------------
A GRPO group whose G candidates ALL earn ~the same reward (all-pass or all-fail) has ~zero
mean-centered advantage (``A_i = r_i - mean(r)`` -> 0 for every i) — a wasted, signal-less update.
DAPO's dynamic sampling detects and resamples such degenerate groups. On CPU we cannot resample the
trainer, so we provide DETECTION only (report-only): ``is_degenerate_group`` flags a single group and
``degenerate_fraction`` measures how many groups in a batch collapsed, so the GPU-box trainer/logger
can act. Never crashes; never changes the reward.

PURE stdlib — imports nothing beyond the standard library (no torch/numpy at import). Loads and tests
with zero ML deps. Consumed by forgeloop/training/train_grpo.py (gated behind cfg.soft_overlong /
cfg.dynamic_sampling, OFF by default) so with both off the reward vector is byte-identical to today.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

# --- Char/token proxy -----------------------------------------------------------------------------
#
# Identical convention to compact_filter._TRUNC_CHAR_PER_TOKEN: this pure-stdlib module has no
# tokenizer (tokenizing needs the model's tokenizer, a torch-adjacent dep), so we use the completion's
# CHARACTER length as a conservative proxy for its TOKEN length against the token budget
# `max_completion_length`. Real tokens average ~3-4 characters of code/text, so char_len is a strict
# LOWER bound on token_len: if the char length already reached the token budget, the token budget was
# essentially exhausted. Keeping the factor at 1.0 (one char per token) makes the penalty deliberately
# CONSERVATIVE — it under-counts how close a completion is to the budget, so a genuinely short
# completion is never penalized. (Kept as a named constant to mirror compact_filter and document the
# shared assumption.)
_CHAR_PER_TOKEN: float = 1.0


def soft_overlong_penalty(completion_text: str,
                          max_completion_length: Optional[int],
                          cache_len: Optional[int]) -> float:
    """Graded DAPO overlong penalty in [0, 1] for one completion (see module docstring for the shape).

    0 while the char-proxy length stays at/below the window start (``max - cache_len``); ramps
    LINEARLY to 1 across the cache window of width ``cache_len``; saturates at 1 at/beyond ``max``.
    Uses the conservative char proxy (>= 1 char per token) documented above, so a short completion
    scores 0. Returns 0.0 (inert) when ``cache_len <= 0`` or ``max_completion_length <= 0`` — there is
    then no window to penalize over. Pure function; no side effects."""
    if not max_completion_length or max_completion_length <= 0:
        return 0.0
    if not cache_len or cache_len <= 0:
        return 0.0
    length = len(completion_text or "") * _CHAR_PER_TOKEN
    window_start = max_completion_length - cache_len
    if length <= window_start:
        return 0.0
    if length >= max_completion_length:
        return 1.0
    # window_start < length < max  ->  linear ramp 0->1 across the cache window (cache_len > 0 here).
    return (length - window_start) / cache_len


def apply_soft_overlong(rewards: Sequence[float],
                        completions: Sequence[str],
                        max_completion_length: Optional[int],
                        cache_len: Optional[int],
                        weight: float) -> List[float]:
    """Subtract ``weight * soft_overlong_penalty(...)`` from each reward — a BOUNDED length penalty.

    Returns a NEW list (never mutates ``rewards``). Because the per-completion penalty is in [0, 1],
    each reward is reduced by at most ``weight``; the integrator keeps ``weight`` small and strictly
    below the all_pass/minimal correctness bonus, so a fully-correct patch can never be pushed below
    an incorrect one (mirrors reward_dense.combine's anchoring; same guarantee as compact_filter).

    No-op (returns a fresh copy unchanged) when ``weight <= 0`` OR ``cache_len <= 0`` OR
    ``max_completion_length <= 0`` — nothing to penalize. Length mismatch raises so a wiring bug can't
    silently drop penalties."""
    rewards = [float(r) for r in rewards]
    completions = list(completions)
    if len(rewards) != len(completions):
        raise ValueError(
            f"apply_soft_overlong: len(rewards)={len(rewards)} != "
            f"len(completions)={len(completions)}")
    if weight is None or weight <= 0:
        return rewards
    if not cache_len or cache_len <= 0:
        return rewards
    if not max_completion_length or max_completion_length <= 0:
        return rewards
    return [r - weight * soft_overlong_penalty(c, max_completion_length, cache_len)
            for r, c in zip(rewards, completions)]


def is_degenerate_group(rewards: Sequence[float], eps: float = 1e-6) -> bool:
    """True when a GRPO group's rewards are all ~equal (max - min <= eps) -> ~zero advantage.

    GRPO's advantage is mean-centered (``A_i = r_i - mean(r)``); if every candidate earns ~the same
    reward (all-pass or all-fail), every advantage is ~0 and the update carries no signal — DAPO's
    dynamic sampling resamples such groups. An empty or singleton group is trivially degenerate (no
    spread to learn from). Pure detection; no side effects, never raises on normal numeric input."""
    vals = [float(r) for r in rewards]
    if len(vals) <= 1:
        return True
    return (max(vals) - min(vals)) <= eps


def degenerate_fraction(groups: Sequence[Sequence[float]], eps: float = 1e-6) -> float:
    """Fraction of reward-groups in ``groups`` that are advantage-collapsed (see is_degenerate_group).

    0.0 for an empty batch (nothing collapsed). Report-only: lets the caller log how much of a batch
    produced no learning signal so the GPU-box trainer can resample (a CPU trainer cannot)."""
    groups = list(groups)
    if not groups:
        return 0.0
    n_degen = sum(1 for g in groups if is_degenerate_group(g, eps))
    return n_degen / len(groups)


# --- DAPO GRPO passthrough knobs ------------------------------------------------------------------
#
# Map ForgeLoop TrainConfig field names -> GRPOConfig kwarg names, mirroring compact_filter's
# _GRPO_PASSTHROUGH. Only fields SET (non-None on cfg) are forwarded; everything defaults to None on
# TrainConfig so an unset knob is never sent. Downstream, train_grpo runs the merged kwargs through
# _supported(GRPOConfig.__init__, ...) so a knob the installed trl's GRPOConfig doesn't define is
# silently dropped (no behavior change on old trl). These are the DAPO recipe knobs:
#   * epsilon / epsilon_high — DAPO's asymmetric "clip-higher" (decouple the low/high PPO clip so
#     low-probability tokens can still be reinforced). On trl these are GRPOConfig.epsilon (the low
#     clip) and GRPOConfig.epsilon_high. `dapo_epsilon_low` maps to `epsilon`.
# The native token-level overlong-shaping / dynamic-sampling that trl>=0.14 may expose belongs on the
# GPU box; add its GRPOConfig name here (defaulting None on TrainConfig) if/when you adopt it.
_GRPO_PASSTHROUGH = (
    ("dapo_epsilon_low", "epsilon"),        # GRPOConfig.epsilon (PPO low clip)
    ("dapo_epsilon_high", "epsilon_high"),  # GRPOConfig.epsilon_high (DAPO clip-higher)
)


def dapo_grpo_kwargs(cfg) -> dict:
    """Collect the SET DAPO passthrough knobs from ``cfg``, keyed by GRPOConfig kwarg names.

    Reads each ``dapo_*`` attribute off ``cfg`` (a TrainConfig); includes it under its GRPOConfig
    kwarg name only when present and non-None. Returns {} when none are set. The result is merged into
    the GRPOConfig kwargs by train_grpo and then filtered by _supported, so on a trl too old to know a
    given knob it is silently ignored — strictly additive, no default-behavior change. Mirrors
    compact_filter.deepswe_grpo_kwargs so the two passthrough sets compose cleanly."""
    out: dict = {}
    for cfg_name, grpo_name in _GRPO_PASSTHROUGH:
        val = getattr(cfg, cfg_name, None)
        if val is not None:
            out[grpo_name] = val
    return out
