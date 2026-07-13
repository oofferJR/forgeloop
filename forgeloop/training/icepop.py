"""IcePop masking (GLM-5 arxiv 2602.15763 Sec 3.2; origin Ring-1T arxiv 2510.18855) — a two-sided
HARD MASK over per-token train/infer probability ratios, plus a train/infer-mismatch MONITOR.

**reward = reality** is untouched here: this module never *scores* correctness, and it never touches
the reward vector at all. It operates purely on token LOG-PROBABILITIES — numbers the training and
inference engines actually emitted for tokens the policy actually sampled — so everything it reports
is grounded in real execution of the two engines, not in any model's opinion.

The mechanism. Modern RL stacks run rollouts on a fast inference engine (vLLM) but compute gradients
on the training engine (HF/torch). The two disagree numerically, so for each sampled token the ratio
``rho = pi_train(token) / pi_infer(token)`` drifts away from 1. IcePop's discrepancy mask::

        pop(rho, lo, hi) = rho   if lo <= rho <= hi
                           0     otherwise

is a two-sided HARD MASK, *not* a PPO clip: a PPO clip SATURATES an out-of-band ratio at the band
edge (the token still pushes the gradient, at capped magnitude), whereas ``pop`` ZEROES it (the token
contributes nothing). GLM-5 uses the symmetric band ``[1/beta, beta]`` with ``beta = 2``; the original
Ring-1T formulation used an explicit asymmetric ``[0.5, 5.0]``. Both are expressible here: pass
``beta`` for the symmetric band, or explicit ``lo``/``hi`` to override it.

Report-only on CPU — stated honestly: this box cannot patch a GRPOTrainer loss (the installed trl
0.12.2 predates GRPOTrainer entirely), so the CPU deliverable is (a) the pure ``icepop_mask``
transform over python lists, usable offline on logged logprobs, and (b) its ``report`` — in
particular ``masked_fraction``, which is a train/infer MISMATCH MONITOR: a rising masked fraction
means the inference engine's distribution is drifting from the trainer's (stale weights, dtype skew,
kernel divergence) and the GPU box should investigate. Actually applying the mask as a per-token loss
multiplier is a FUTURE GPU-side GRPOTrainer patch; the ``icepop_grpo_kwargs`` passthrough below ships
the config knobs today (inert — no current GRPOConfig understands them; ``_supported`` in train_grpo
silently drops unknown kwargs, so forwarding them changes nothing until a trl grows the feature).

PURE stdlib — imports nothing beyond the standard library (no torch/numpy at import); ratios are
formed elementwise via ``math.exp`` of logprob differences, with overflow handled by comparing the
difference against the band in LOG space (an astronomically large ratio is simply out-of-band and
masked; it never crashes). OFF by default: nothing in the training path calls this unless the
integrator wires it behind a cfg gate, and with it off behavior is byte-identical to today.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


def _band(beta: float, lo: Optional[float], hi: Optional[float]) -> Tuple[float, float]:
    """Resolve the (lo, hi) ratio band: explicit lo/hi win; otherwise the symmetric [1/beta, beta].

    Explicit bounds may be asymmetric (the original Ring-1T band is [0.5, 5.0]); when either is given
    BOTH must be given (a half-specified band is a wiring bug — raise, don't guess the other side).
    Validation: lo must be > 0 (a ratio is positive; lo == 0 would silently disable the lower mask),
    hi must be > lo. For the symmetric form beta must be > 1 so that 1/beta < beta is a real band."""
    if (lo is None) != (hi is None):
        raise ValueError("icepop: pass BOTH lo and hi (or neither, to use the symmetric beta band)")
    if lo is None:
        if beta is None or not math.isfinite(beta) or beta <= 1.0:
            raise ValueError(f"icepop: beta must be a finite float > 1 (got {beta!r})")
        return 1.0 / beta, float(beta)
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f <= 0.0 or hi_f <= lo_f:
        raise ValueError(f"icepop: need finite 0 < lo < hi (got lo={lo!r}, hi={hi!r})")
    return lo_f, hi_f


def icepop_mask(logprobs_train: Sequence[float],
                logprobs_infer: Sequence[float],
                beta: float = 2.0,
                lo: Optional[float] = None,
                hi: Optional[float] = None) -> Tuple[List[float], Dict]:
    """Per-token IcePop hard mask over train/infer logprobs -> (multipliers, report).

    For token i, ``rho_i = exp(logprobs_train[i] - logprobs_infer[i])`` is the train/infer probability
    ratio of the token the policy ACTUALLY SAMPLED. The returned ``multipliers[i]`` is ``rho_i`` when
    ``lo <= rho_i <= hi`` (token kept, at its true ratio) and ``0.0`` otherwise (token's gradient
    zeroed — a hard mask, not a clip). The band is the symmetric ``[1/beta, beta]`` unless BOTH
    ``lo``/``hi`` are given explicitly (see _band).

    Overflow safety: the in/out-of-band decision is made on the logprob DIFFERENCE in LOG space
    (``diff`` vs ``log(lo)``/``log(hi)``), so a huge difference never reaches ``math.exp`` — it is
    simply out-of-band with multiplier 0.0. A non-finite difference (nan/inf logprobs) is likewise
    treated as out-of-band and masked, never raised.

    Raises ValueError on mismatched input lengths (a misaligned token stream must not be silently
    zipped short) and on an invalid band (see _band). Empty inputs yield ([], report) with
    ``n_tokens == 0`` and ``masked_fraction == 0.0``.

    The report dict is the CPU-side monitor payload:
      * ``n_tokens``        — tokens examined,
      * ``n_masked``        — tokens zeroed (out-of-band),
      * ``masked_fraction`` — ``n_masked / n_tokens`` (0.0 when empty) — the train/infer mismatch
                              signal to log/alert on,
      * ``band``            — the resolved ``(lo, hi)`` ratio band actually used.

    Pure function; no side effects; never touches rewards (report-only on CPU — the loss-side
    application is a future GPU GRPOTrainer patch, per the module docstring)."""
    lp_train = [float(x) for x in logprobs_train]
    lp_infer = [float(x) for x in logprobs_infer]
    if len(lp_train) != len(lp_infer):
        raise ValueError(
            f"icepop_mask: len(logprobs_train)={len(lp_train)} != "
            f"len(logprobs_infer)={len(lp_infer)}")
    lo_f, hi_f = _band(beta, lo, hi)
    log_lo, log_hi = math.log(lo_f), math.log(hi_f)

    multipliers: List[float] = []
    n_masked = 0
    for t, i in zip(lp_train, lp_infer):
        diff = t - i
        # Decide in LOG space so an extreme diff never reaches math.exp (overflow-proof); a
        # non-finite diff (nan/inf inputs) fails the band test below and is masked, not raised.
        if math.isfinite(diff) and log_lo <= diff <= log_hi:
            multipliers.append(math.exp(diff))  # in-band: keep the token at its true ratio rho
        else:
            multipliers.append(0.0)             # out-of-band: hard-zero (mask, not clip)
            n_masked += 1

    n_tokens = len(multipliers)
    report = {
        "n_tokens": n_tokens,
        "n_masked": n_masked,
        "masked_fraction": (n_masked / n_tokens) if n_tokens else 0.0,
        "band": (lo_f, hi_f),
    }
    return multipliers, report


def icepop_report(logprobs_train: Sequence[float],
                  logprobs_infer: Sequence[float],
                  beta: float = 2.0,
                  lo: Optional[float] = None,
                  hi: Optional[float] = None) -> Dict:
    """Convenience: just the monitor report (masked_fraction et al.), discarding the multipliers.

    This is the piece a CPU logger actually wants — call it per completion (or per batch of
    concatenated tokens) on logged train/infer logprobs and track ``masked_fraction`` over time; a
    climb means the inference engine is drifting from the trainer. Same validation and overflow
    behavior as icepop_mask."""
    _, report = icepop_mask(logprobs_train, logprobs_infer, beta=beta, lo=lo, hi=hi)
    return report


# --- IcePop GRPO passthrough knobs -----------------------------------------------------------------
#
# Map ForgeLoop TrainConfig field names -> GRPOConfig kwarg names, mirroring dapo._GRPO_PASSTHROUGH /
# compact_filter._GRPO_PASSTHROUGH. INERT TODAY, stated honestly: no released GRPOConfig defines these
# kwargs, so after train_grpo merges them they are ALWAYS dropped by _supported(GRPOConfig.__init__,
# ...) on any installed trl — forwarding them changes nothing. They exist so that (a) the config
# surface for the future GPU-side loss patch is already named and documented, and (b) if/when a trl
# (or our own GRPOTrainer subclass) grows IcePop masking under these names, turning it on is a config
# edit, not a code change. All default None on TrainConfig -> unset knobs are never sent.
_GRPO_PASSTHROUGH = (
    ("icepop_beta", "icepop_beta"),  # symmetric band [1/beta, beta] (GLM-5 uses beta=2)
    ("icepop_lo", "icepop_lo"),      # explicit lower ratio bound (Ring-1T used 0.5)
    ("icepop_hi", "icepop_hi"),      # explicit upper ratio bound (Ring-1T used 5.0)
)


def icepop_grpo_kwargs(cfg) -> dict:
    """Collect the SET icepop_* passthrough knobs from ``cfg``, keyed by their GRPOConfig kwarg names.

    Reads each ``icepop_*`` attribute off ``cfg`` (a TrainConfig); includes it only when present and
    non-None. Returns {} when none are set. Merged into the GRPOConfig kwargs by train_grpo and then
    filtered by _supported — and since NO current trl defines these kwargs, they are always dropped
    today (inert by construction; see the passthrough comment above). Mirrors dapo.dapo_grpo_kwargs /
    compact_filter.deepswe_grpo_kwargs so the passthrough sets compose cleanly."""
    out: dict = {}
    for cfg_name, grpo_name in _GRPO_PASSTHROUGH:
        val = getattr(cfg, cfg_name, None)
        if val is not None:
            out[grpo_name] = val
    return out
