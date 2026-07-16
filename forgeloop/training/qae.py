"""QAE — Quantile Advantage Estimation (arXiv:2509.22611, ICLR 2026) — swap GRPO's group-MEAN
baseline for a group-wise K-QUANTILE baseline.

**reward = reality** is untouched here: this module never scores correctness and never reshapes the
reward vector the trainer optimizes. It re-BASELINES an already-computed, execution-derived group
reward vector — pure credit-assignment arithmetic over real verifier outcomes.

The mechanism. GRPO's advantage is ``A_i = (r_i - mean(r_group)) / std``. QAE's diagnosis: under a
mean baseline EVERY group member gets a nonzero advantage of some sign, so easy groups spray small
negative gradient across their many successes and hard groups spray small positive gradient across
their many failures — the entropy oscillation RLVR runs are known for. Replacing the mean with the
group's K-quantile induces a two-regime gate (exact under binary rewards, with the type-1
inverse-CDF quantile below):

  * HARD prompt (success rate p <= 1-K): the quantile is 0, so ONLY the rare correct responses get
    a positive advantage; the failures get exactly 0 (not a small negative).
  * EASY prompt (p > 1-K): the quantile is 1, so ONLY the remaining failures get a negative
    advantage; the routine successes get exactly 0 (not a small positive).

Roughly GRESO's philosophy applied INSIDE the group: spend gradient only where the group carries
signal. The paper (Qwen3-8B + Clip-Higher) reports AIME'24 pass@1 39.69 -> 48.23 — but that
evidence is MATH-ONLY; treat QAE on code as an A/B hypothesis for ForgeLoop's own harness, not a
proven upgrade.

Honestly stated CPU role (the icepop.py pattern): a baseline swap CANNOT be emulated by reward
shaping — trl's GRPOTrainer re-centers on the mean downstream, and shifting a whole group by a
constant is invisible to mean-centering. So on this box the deliverables are (a) the pure
:func:`quantile_baseline` / :func:`qae_advantages` transforms, ready for the future GPU-side
GRPOTrainer patch and usable offline on logged reward vectors, (b) :func:`qae_report`, the
report-only monitor train_grpo logs per group when ``cfg.qae`` (which members change advantage SIGN
under QAE vs the mean baseline — a preview of how differently the update would credit this group),
and (c) the ``qae_*`` GRPOConfig passthrough knobs (INERT today: no released GRPOConfig defines
them, ``_supported`` drops them; they name the config surface so enabling the future patch is a
config edit).

PURE stdlib (only ``math``). Loads + tests with zero ML deps (no torch/numpy at import). OFF by
default: nothing consults this module unless ``cfg.qae`` is set, and the reward vector is
byte-identical either way (report-only on CPU).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

# Default quantile level K. The two-regime gate needs K in (0, 1); higher K = a stricter bar for
# "this success deserves positive advantage" on hard prompts (and a laxer one for "this failure
# deserves negative advantage" on easy prompts). The paper sweeps K per model/budget — there is no
# universal best; 0.75 is a mid-range starting point for ForgeLoop's own A/B, nothing more.
K_DEFAULT = 0.75

# Std floor mirroring GRPO's advantage denominator epsilon — never divide by a zero spread.
EPS_DEFAULT = 1e-4


def validate_k(k: float) -> float:
    """Single owner of the legal quantile range: return ``float(k)`` or raise ValueError.

    k must be a finite float in (0, 1] — k=1 is the group max (legal, extreme); k<=0 would always
    pick the min and disable the two-regime gate, a wiring bug (raise, don't guess; same fail-fast
    style as icepop._band). Used by quantile_baseline, qae_report, AND train_grpo's config-time
    validation, so a bad ``qae_k`` fails in dry-run with the same message it would fail with
    anywhere else."""
    kf = float(k)
    if not (math.isfinite(kf) and 0.0 < kf <= 1.0):
        raise ValueError(f"qae: k must be a finite float in (0, 1] (got {k!r})")
    return kf


def quantile_baseline(rewards: Sequence[float], k: float = K_DEFAULT) -> float:
    """The group's K-quantile under the type-1 (inverse-CDF) definition: sort ascending and take
    index ``ceil(k * n) - 1`` (clamped). No interpolation — the baseline is always an OBSERVED
    reward value, which is what makes the two-regime gate exact for binary rewards: with success
    rate p, the baseline is 1 iff p > 1-k, else 0.

    Raises ValueError on an empty group or k outside (0, 1] (validate_k owns the range rule)."""
    vals = sorted(float(r) for r in rewards)
    if not vals:
        raise ValueError("qae: quantile_baseline needs a non-empty reward group")
    kf = validate_k(k)
    idx = math.ceil(kf * len(vals)) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(vals):
        idx = len(vals) - 1
    return vals[idx]


def qae_advantages(rewards: Sequence[float], k: float = K_DEFAULT,
                   eps: float = EPS_DEFAULT, scale: bool = True) -> List[float]:
    """QAE advantages: ``A_i = (r_i - quantile_K(group)) / (std(group) + eps)`` — the paper's Eq. 3
    with the mean swapped for the K-quantile (the one-line change). ``scale=False`` skips the /std
    (the Dr.GRPO composition: std-removal is a SEPARATE, already-shipped recipe — grpo_scale_rewards
    — and this function must not double-own it).

    Population std (the GRPO convention). Returns a new list; never mutates. Validation is
    quantile_baseline's (empty group / bad k raise)."""
    vals = [float(r) for r in rewards]
    b = quantile_baseline(vals, k)
    if not scale:
        return [v - b for v in vals]
    n = len(vals)
    mean = math.fsum(vals) / n
    var = math.fsum((v - mean) ** 2 for v in vals) / n
    denom = math.sqrt(var) + float(eps)
    return [(v - b) / denom for v in vals]


def qae_report(rewards: Sequence[float], k: float = K_DEFAULT) -> Dict:
    """Report-only CPU monitor: how differently would QAE credit this group vs the mean baseline?

    For each member, compare the SIGN of its mean-baseline advantage (r_i - mean) against its
    QAE advantage (r_i - quantile_K). The interesting counts:

      * ``n_zeroed``    — members whose mean-baseline advantage is nonzero but QAE gives ~0 (they
                          sit AT the quantile): gradient the mean baseline sprays that QAE gates off.
      * ``n_sign_flips``— members whose advantage changes sign entirely (nonzero on both baselines).
      * ``regime``      — "hard" when the quantile sits at/below the mean (positive credit is being
                          concentrated on rare high rewards), "easy" when above (negative credit is
                          being concentrated on rare low rewards), "flat" for a zero-spread group.

    Signs are computed on UNSCALED advantages (the shared positive /std cannot change a sign).
    Returns zeros/"flat" shape for an empty group rather than raising — a monitor must never crash
    the reward path (mirrors icepop's never-raise-on-data posture; bad k still raises: config bug)."""
    kf = validate_k(k)
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return {"n_members": 0, "n_zeroed": 0, "n_sign_flips": 0,
                "zeroed_fraction": 0.0, "regime": "flat", "baseline": 0.0, "k": kf}
    b = quantile_baseline(vals, kf)
    mean = math.fsum(vals) / n
    tol = 1e-12
    n_zeroed = 0
    n_sign_flips = 0
    for v in vals:
        a_mean = v - mean
        a_qae = v - b
        if abs(a_qae) <= tol and abs(a_mean) > tol:
            n_zeroed += 1
        elif abs(a_qae) > tol and abs(a_mean) > tol and (a_qae > 0) != (a_mean > 0):
            n_sign_flips += 1
    spread = max(vals) - min(vals)
    if spread <= tol:
        regime = "flat"
    elif b <= mean:
        regime = "hard"
    else:
        regime = "easy"
    return {
        "n_members": n,
        "n_zeroed": n_zeroed,
        "n_sign_flips": n_sign_flips,
        "zeroed_fraction": n_zeroed / n,
        "regime": regime,
        "baseline": b,
        "k": kf,
    }


# --- QAE GRPO passthrough knobs ---------------------------------------------------------------------
#
# Map ForgeLoop TrainConfig field names -> GRPOConfig kwarg names, mirroring icepop._GRPO_PASSTHROUGH.
# INERT TODAY, stated honestly: no released GRPOConfig defines these kwargs, so after train_grpo merges
# them they are ALWAYS dropped by _supported(GRPOConfig.__init__, ...) on any installed trl. They exist
# so the config surface for the future GPU-side baseline-swap patch is already named, and turning it on
# later is a config edit, not a code change.
_GRPO_PASSTHROUGH = (
    ("qae_k", "qae_k"),  # quantile level K for the group baseline (paper's one hyperparameter)
)


def qae_grpo_kwargs(cfg) -> dict:
    """Collect the SET qae_* passthrough knobs from ``cfg``, keyed by their GRPOConfig kwarg names.

    Includes each only when present and non-None; {} when none are set. Merged into the GRPOConfig
    kwargs by train_grpo and then filtered by _supported — always dropped on today's trl (inert by
    construction). Mirrors icepop.icepop_grpo_kwargs exactly."""
    out: dict = {}
    for cfg_name, grpo_name in _GRPO_PASSTHROUGH:
        val = getattr(cfg, cfg_name, None)
        if val is not None:
            out[grpo_name] = val
    return out
