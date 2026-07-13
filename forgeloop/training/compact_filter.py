"""GRPO++ compact filtering (DeepSWE) — MASK uninformative, budget-truncated trajectories.

**reward = reality** is untouched here: this module never *scores* anything. It only decides, from
the EXECUTED failure category and the raw completion text, which trajectories are *uninformative*
(the model ran out of budget) versus genuinely wrong, and neutralizes the uninformative ones so they
contribute ~0 gradient to the GRPO update.

Why mask instead of score-0? A trajectory that hit the timeout / max-context / max-steps budget is
**uninformative, not incorrect**. Rewarding it (score high) teaches nothing; punishing it (score 0 /
negative) teaches the policy to fear *giving up* even when it was on the right track but merely slow —
a spurious signal. DeepSWE's compact filtering removes these samples from the update entirely.

CPU-buildable equivalent of true loss masking
----------------------------------------------
On the GPU box (trl >= 0.14) the faithful implementation is a per-token loss mask that zeroes the
loss contribution of masked completions (e.g. `mask_truncated_completions` on GRPOConfig, exposed
here via ``deepswe_grpo_kwargs``). We cannot run trl >= 0.14 on the CPU dev box, so
``apply_compact_filter`` implements the arithmetic equivalent on the REWARD vector: it replaces each
masked sample's reward with the MEAN of the UNMASKED rewards. GRPO computes a *mean-centered*
advantage (A_i = r_i - mean(r)); a sample whose reward equals the group mean has advantage ~0, so it
contributes ~0 gradient — i.e. it is effectively excluded from the update, exactly like a loss mask,
without needing the newer trl hook. The two knobs are complementary: use the reward-mean substitution
everywhere (works on any trl), and additionally set the GRPOConfig loss-mask knob on trl >= 0.14.

PURE stdlib — imports nothing beyond the standard library (no torch/numpy at import). Loads and tests
with zero ML deps. Consumed by forgeloop/training/train_grpo.py (gated behind cfg.compact_filter, OFF
by default) so that with compact filtering off the reward vector is byte-identical to today.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

# --- Truncation heuristic -------------------------------------------------------------------------
#
# We do not have the token count of a completion in this pure-stdlib module (tokenizing needs the
# model's tokenizer, a torch-adjacent dep). Instead we use a CONSERVATIVE character proxy for the
# generation budget `max_completion_length` (which is measured in TOKENS): assume >= 1 character per
# token, so a completion whose CHARACTER length has already reached a fraction of the token budget is
# almost certainly at (or over) the token budget too. Because 1 token is on average ~3-4 characters
# of code/text, char_len >= token_budget is a strict LOWER bound on "this hit the budget" — we make
# it stricter still with a fraction < 1.0 only to catch completions that end mid-token. The proxy is
# deliberately conservative (we require BOTH the length threshold AND the absence of a natural
# terminator) so we never mask a short, complete answer.
#
# char_threshold = max_completion_length * _TRUNC_CHAR_PER_TOKEN. With the factor at 1.0 this means
# "as many characters as the token budget" — since real tokens average several chars, reaching this
# in characters already implies the token budget was essentially exhausted.
_TRUNC_CHAR_PER_TOKEN: float = 1.0

# Natural terminators: if the completion ends with one of these (after rstrip), the model chose to
# stop — it is COMPLETE, not truncated — so we do NOT mask it even if it is long. Kept deliberately
# small and code-oriented (this repo's completions are patches / code blocks). A closing fence, a
# closed brace/paren/bracket, or common sentence/statement enders all indicate a deliberate stop.
_NATURAL_TERMINATORS: Tuple[str, ...] = (
    "```",      # closed markdown code fence (the coder emits fenced file blocks)
    "```\n",
    "}",        # closed block (rust/js/c-family)
    ")",
    "]",
    ".",        # end of a sentence / statement
    "!",
    "?",
    ";",        # end of a statement
    ":",        # rare, but a deliberate stop (e.g. header line)
)


def _looks_truncated(completion_text: str, max_completion_length: Optional[int]) -> bool:
    """True when `completion_text` looks cut off at the generation budget.

    Conservative: requires BOTH (a) the character length reaching the char proxy of the token budget
    AND (b) the absence of any natural terminator at the end. Either condition alone is insufficient —
    a long-but-completed answer (ends with a terminator) is NOT truncated, and a short answer can
    never be truncated. Returns False when there is no budget to compare against."""
    if not max_completion_length or max_completion_length <= 0:
        return False
    text = completion_text or ""
    threshold = max_completion_length * _TRUNC_CHAR_PER_TOKEN
    if len(text) < threshold:
        return False
    stripped = text.rstrip()
    if not stripped:
        # long run of whitespace with no content: treat as degenerate/truncated.
        return True
    for term in _NATURAL_TERMINATORS:
        if stripped.endswith(term):
            return False
    return True


def should_mask(failure_type: Optional[str],
                completion_text: str,
                max_completion_length: Optional[int],
                mask_timeout: bool = True,
                mask_truncated: bool = True,
                gave_up: bool = False) -> Tuple[bool, str]:
    """Decide whether a single trajectory is BUDGET-TRUNCATED / uninformative and should be masked.

    Mask (return True) when ANY of:
      * the EXECUTED failure_type is "timeout" and `mask_timeout` — the verifier's real toolchain
        killed the check for running past the time budget (see command_verifier.classify_failure);
        the trajectory ran out of wall-clock, it is not "wrong".
      * the completion looks truncated at the generation budget and `mask_truncated` — the character
        length reached the conservative char proxy of `max_completion_length` with no natural
        terminator (see _looks_truncated). This catches max-context / max-generation-length cutoffs.
      * `gave_up` — an explicit caller signal that this trajectory hit max-steps / gave up.

    Returns (masked, reason). `reason` is "" when not masked, else one of "timeout", "truncated",
    "gave_up" (the first matching cause). Pure function; no side effects."""
    if mask_timeout and failure_type == "timeout":
        return True, "timeout"
    if gave_up:
        return True, "gave_up"
    if mask_truncated and _looks_truncated(completion_text, max_completion_length):
        return True, "truncated"
    return False, ""


def apply_compact_filter(rewards: Sequence[float],
                         masks: Sequence[bool],
                         mode: str = "mean") -> List[float]:
    """Neutralize masked samples so they contribute ~0 gradient to the mean-centered GRPO advantage.

    For every masked index, replace its reward with the MEAN of the UNMASKED rewards. GRPO's
    advantage is A_i = r_i - mean(r_group); a sample whose reward equals the (unmasked) mean lands at
    advantage ~0 and so contributes ~0 gradient — the CPU-buildable equivalent of a per-token loss
    mask (see module docstring). Unmasked samples are returned unchanged.

    Edge cases:
      * `masks` all False (or empty)  -> `rewards` returned unchanged (as a new list).
      * ALL samples masked            -> a list of zeros (no unmasked mean exists; every sample is
        uninformative, so the whole group produces ~0 signal).

    `mode` is currently always "mean" (documented, kept for forward-compat / API stability); any
    other value raises so a typo can't silently change behavior. Length mismatch raises."""
    if mode != "mean":
        raise ValueError(f"apply_compact_filter: unsupported mode {mode!r} (only 'mean')")
    rewards = list(rewards)
    masks = list(masks)
    if len(rewards) != len(masks):
        raise ValueError(
            f"apply_compact_filter: len(rewards)={len(rewards)} != len(masks)={len(masks)}")

    if not any(masks):
        return [float(r) for r in rewards]

    unmasked = [float(r) for r, m in zip(rewards, masks) if not m]
    if not unmasked:
        # ALL masked -> no reference mean; zero the whole group (contributes ~0 signal).
        return [0.0 for _ in rewards]

    mean_unmasked = sum(unmasked) / len(unmasked)
    return [mean_unmasked if m else float(r) for r, m in zip(rewards, masks)]


# --- DeepSWE GRPO++ passthrough knobs -------------------------------------------------------------
#
# Map ForgeLoop TrainConfig field names -> GRPOConfig kwarg names. Only fields that are SET
# (non-None on cfg) are forwarded; everything defaults to None on TrainConfig so an unset knob is
# never sent. Downstream, train_grpo runs the merged kwargs through _supported(GRPOConfig.__init__,
# ...) so a knob the installed trl's GRPOConfig doesn't define is silently dropped (no behavior
# change on old trl). These are the DeepSWE GRPO++ recipe knobs.
_GRPO_PASSTHROUGH: Tuple[Tuple[str, str], ...] = (
    ("grpo_loss_type", "loss_type"),
    ("grpo_epsilon_high", "epsilon_high"),
    ("grpo_scale_rewards", "scale_rewards"),
    ("grpo_beta", "beta"),
    ("grpo_mask_truncated_completions", "mask_truncated_completions"),
    # Batch-10: GSPO (arXiv:2507.18071, Qwen) — sequence-level importance sampling. A SEPARATE
    # GRPOConfig axis from loss_type; requires trl>=0.20 (silently dropped by _supported on anything
    # older, the pinned 0.12.2 included). Pair ONLY with loss_type='grpo': per-token-summing loss
    # types mis-weight sequences under sequence-level IS (trl issue #3823) — train_grpo warns on a
    # bad pairing via _validate_loss_recipe.
    ("grpo_importance_sampling_level", "importance_sampling_level"),
)


def deepswe_grpo_kwargs(cfg) -> dict:
    """Collect the SET DeepSWE GRPO++ passthrough knobs from `cfg`, keyed by GRPOConfig names.

    Reads each `grpo_*` attribute off `cfg` (a TrainConfig); includes it under its GRPOConfig kwarg
    name only when present and non-None. Returns {} when none are set. The result is merged into the
    GRPOConfig kwargs by train_grpo and then filtered by _supported, so on a trl too old to know a
    given knob it is silently ignored — strictly additive, no default-behavior change."""
    out: dict = {}
    for cfg_name, grpo_name in _GRPO_PASSTHROUGH:
        val = getattr(cfg, cfg_name, None)
        if val is not None:
            out[grpo_name] = val
    return out
