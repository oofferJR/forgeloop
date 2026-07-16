"""VeRPO density-CALIBRATED per-check weights (arXiv:2601.03525, TeleAI) — fix cardinality bias.

**reward = reality.** Like reward_dense.difficulty_weights, every input here is an EMPIRICAL
per-check pass-rate measured from executed pass/fail vectors across the sampled GRPO group. No model
scores anything; this module is pure arithmetic over those measured rates.

The problem it fixes (VeRPO's "cardinality bias"): real test suites are lopsided — MANY easy checks
and FEW hard "frontier" checks. The Batch-2 difficulty weighting (w = exp(-alpha*rho), reward_dense)
up-weights each hard check individually, but because weights are L1-normalized, a large CROWD of
easy checks still soaks up most of the total credit mass: ten easy checks at small-but-equal weight
collectively outweigh the one frontier check the group is actually learning. Progress on the crowd
is then rewarded more than progress at the frontier, which is backwards.

VeRPO's fix divides each check's difficulty weight by an estimate of how CROWDED its pass-rate
neighborhood is — a Gaussian kernel-density estimate over the group's observed pass-rates::

    w'_j = exp(-alpha * rho_j) / (N_hat(rho_j) + delta)

A check sitting in a dense cluster of same-difficulty siblings shares its cluster's credit; a lone
frontier check keeps its full difficulty weight. `delta > 0` bounds the boost a sparse region can
get (and guards the division). VeRPO's own ablation found this calibration is LOAD-BEARING:
uncalibrated difficulty weighting underperformed even plain outcome-reward GRPO — which is also why
this ships as a mode of the EXISTING anchored dense term rather than a new unanchored reward.

Directly relevant negative result (arXiv:2605.02944): NAIVE pass-rate/partial-credit rewards do not
reliably beat binary rewards in critic-free RL — partial-pass solutions within one GRPO group can
pull conflicting gradient directions that cancel (see cancel_audit.py for the measurable monitor).
Density calibration concentrates the partial-credit margin on the sparse frontier checks instead of
spreading it across the interchangeable easy crowd, which is exactly the miscalibration 2605.02944
blames. The anchor invariant is unchanged: calibrated weights feed the SAME
reward_dense.dense_partial_credit -> reward_dense.combine path, so the dense contribution stays
strictly below the all-pass bonus and a partial pass can never rival an end-to-end pass.

Wiring: OFF by default behind ``RewardWeights.dense_calibration = "difficulty"`` (the Batch-2
behavior, byte-identical). Setting it to ``"verpo"`` swaps difficulty_weights for
:func:`calibrated_weights` inside reward.score_completion's dense block — same {command: weight}
contract, same anchoring, nothing else changes. Both modes are inert unless ``dense`` is enabled.

PURE stdlib (only ``math``). Loads + tests with zero ML deps (no torch/numpy at import).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

# Kernel bandwidth for the pass-rate KDE. Pass-rates live in [0, 1]; 0.1 resolves ~10 difficulty
# neighborhoods, wide enough that near-identical rates (0.90 vs 0.92) share a cluster and narrow
# enough that easy (rho~1) and frontier (rho~0) checks never blur together.
BANDWIDTH_DEFAULT = 0.1

# Density damping floor. The KDE below is a proper density on the rho axis (integrates to ~1 over
# the real line), so its typical magnitude around an occupied neighborhood is O(1); delta = 0.25
# bounds the sparse-region boost at ~4x without ever letting the division run away. Relative
# weighting only — the L1 normalization in calibrated_weights cancels any global scale.
DELTA_DEFAULT = 0.25

_SQRT_2PI = math.sqrt(2.0 * math.pi)

# The ONE authoritative set of dense-weighting modes. Every validation layer (resolve_weights
# here, reward._validate_shaping_anchor, train_grpo._validate_loss_recipe) consults THIS tuple via
# validate_calibration, so adding a mode is a one-file change and the layers can never disagree.
CALIBRATION_MODES = ("difficulty", "verpo")


def validate_calibration(mode: str, bandwidth: Optional[float] = None) -> None:
    """Single owner for dense-calibration config validation — raise on a bad mode, and (when the
    mode is 'verpo' and a bandwidth is supplied) on a degenerate KDE bandwidth. Called from every
    validation layer: train_grpo._validate_loss_recipe (config time, before any rollout),
    reward._validate_shaping_anchor (first scored completion), and resolve_weights (the dispatch
    itself) — defense in depth with ONE definition of legal, so a typo'd mode or bandwidth=0 can
    never survive dry-run only to crash mid-training inside the dense block."""
    if mode not in CALIBRATION_MODES:
        raise ValueError(
            f"dense_calibration must be one of {CALIBRATION_MODES} (got {mode!r}); an unknown "
            "mode must not silently fall back — it would corrupt any A/B between the modes.")
    if mode == "verpo" and bandwidth is not None:
        b = float(bandwidth)
        if not (math.isfinite(b) and b > 0.0):
            raise ValueError(
                f"verpo_bandwidth must be a finite float > 0 (got {bandwidth!r}); a degenerate "
                "KDE bandwidth would otherwise only raise on the first FAILING completion, "
                "mid-training.")


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def density_estimate(rho: float, rhos, bandwidth: float = BANDWIDTH_DEFAULT) -> float:
    """Gaussian kernel-density estimate of the pass-rate distribution at ``rho``.

    ``rhos`` is the group's observed per-check pass-rates (any iterable of floats in [0, 1]; values
    outside are clamped, mirroring difficulty_weights' defensive clamp). The estimate is the standard
    KDE ``N_hat(r) = (1/n) * sum_k phi((r - rho_k) / h) / h`` with the Gaussian kernel ``phi`` and
    bandwidth ``h`` — larger where many checks share a difficulty neighborhood, small where a check
    sits alone. Returns 0.0 for an empty sample (the caller's ``+ delta`` keeps the division safe).

    Raises ValueError on a non-positive/non-finite bandwidth (a degenerate kernel is a wiring bug —
    raise, don't guess; same fail-fast style as icepop._band)."""
    if not (math.isfinite(bandwidth) and bandwidth > 0.0):
        raise ValueError(f"verpo: bandwidth must be a finite float > 0 (got {bandwidth!r})")
    pts = [_clamp01(float(r)) for r in rhos]
    n = len(pts)
    if n == 0:
        return 0.0
    r = _clamp01(float(rho))
    acc = 0.0
    for p in pts:
        z = (r - p) / bandwidth
        acc += math.exp(-0.5 * z * z) / (_SQRT_2PI * bandwidth)
    return acc / n


def calibrated_weights(group_pass_rates: dict, alpha: float = 2.0,
                       bandwidth: float = BANDWIDTH_DEFAULT,
                       delta: float = DELTA_DEFAULT,
                       normalize: bool = True) -> Dict[str, float]:
    """Map each check command -> a density-CALIBRATED difficulty weight (the VeRPO scheme).

    Drop-in replacement for reward_dense.difficulty_weights — the SAME contract in and out:
    ``group_pass_rates`` is {command: rho} with rho the fraction of the sampled GRPO group's
    completions in which that check actually PASSED (measured per-check pass/fail vectors), and the
    result is {command: weight}, L1-normalized when ``normalize`` so dense_partial_credit stays a
    clean weighted fraction. Returns {} for empty input.

    Per check j::

        w'_j = exp(-alpha * rho_j) / (N_hat(rho_j) + delta)

    The numerator is the Batch-2 difficulty term (harder check == lower rho == worth more). The
    denominator is the KDE of the group's pass-rate distribution AT this check's own rate: a check
    in a crowded difficulty neighborhood splits that neighborhood's credit, a lone frontier check
    keeps its full weight. With every check at the SAME rho the density is constant and the
    normalized result is IDENTICAL to difficulty_weights — calibration only bites when the suite is
    lopsided, which is exactly the cardinality-bias case.

    ``delta`` is clamped to a small positive floor (never <= 0: the division must stay bounded even
    if a caller passes 0). rho values are clamped to [0, 1] like difficulty_weights. Bandwidth
    validation is density_estimate's (raises on <= 0)."""
    if not group_pass_rates:
        return {}
    if not (math.isfinite(bandwidth) and bandwidth > 0.0):
        raise ValueError(f"verpo: bandwidth must be a finite float > 0 (got {bandwidth!r})")
    d = float(delta)
    if not math.isfinite(d) or d <= 0.0:
        d = DELTA_DEFAULT
    # Clamp ONCE into (cmd, rho) pairs — the KDE sample and each check's numerator must read the
    # SAME clamped rate, and re-clamping per kernel call would be O(C^2) wasted list churn.
    items = [(cmd, _clamp01(0.0 if rho is None else float(rho)))
             for cmd, rho in group_pass_rates.items()]
    n = len(items)

    weights: Dict[str, float] = {}
    for cmd, r in items:
        # Inline Gaussian KDE over the pre-clamped sample — identical math to density_estimate,
        # without its defensive re-clamp/validation (already done above, once).
        acc = 0.0
        for _, p in items:
            z = (r - p) / bandwidth
            acc += math.exp(-0.5 * z * z) / (_SQRT_2PI * bandwidth)
        weights[cmd] = math.exp(-alpha * r) / (acc / n + d)

    if normalize:
        total = math.fsum(weights.values())
        if total > 0.0:
            weights = {cmd: w / total for cmd, w in weights.items()}
    return weights


def resolve_weights(group_pass_rates: dict, calibration: str, alpha: float = 2.0,
                    bandwidth: Optional[float] = None,
                    delta: Optional[float] = None) -> Dict[str, float]:
    """Dispatch the dense term's weighting mode — the ONE switch reward.score_completion consults.

    ``calibration`` is ``"difficulty"`` (Batch-2 exp(-alpha*rho), byte-identical default) or
    ``"verpo"`` (density-calibrated, this module). Anything else raises ValueError via
    validate_calibration — an unknown mode silently falling back to either behavior would make an
    A/B lie. ``bandwidth``/``delta`` default to the module constants when None (they are only read
    in verpo mode)."""
    validate_calibration(calibration, bandwidth)
    if calibration == "difficulty":
        from forgeloop.training import reward_dense
        return reward_dense.difficulty_weights(group_pass_rates, alpha)
    return calibrated_weights(
        group_pass_rates, alpha,
        bandwidth=BANDWIDTH_DEFAULT if bandwidth is None else bandwidth,
        delta=DELTA_DEFAULT if delta is None else delta)
