"""GRESO pre-rollout task skipping (arxiv 2506.02177, NeurIPS'25) — skip predicted zero-variance prompts.

**reward = reality** is untouched here: this module never *scores* correctness. It only decides which
tasks are WORTH ROLLING OUT next epoch, based on what the real verifier already showed us. A GRPO group
whose G candidates all earned ~the same reward (all-pass or all-fail) has ~zero mean-centered advantage
— a wasted, signal-less update. GRESO ("GRPO with Efficient Selective Rollout") observes that
zero-variance-ness is highly AUTOCORRELATED per prompt across epochs: a task that collapsed the last z
epochs in a row will very likely collapse again. So before rollout it skips such tasks
probabilistically, with an EXPLORATION FLOOR so no task is ever permanently abandoned::

    p_skip(task) = 1 - p_e ** z(task)

where ``z(task)`` is the task's CONSECUTIVE run-length of zero-variance epochs and ``p_e`` in (0, 1]
(strictly > 0) is the per-epoch keep base. ``z = 0`` (fresh / recently informative task) gives
``p_skip = 0`` — never skipped. As z grows, p_skip -> 1 but never reaches it: the keep probability
``p_e**z`` stays strictly positive, so every task is eventually revisited and gets the chance to prove
its group is no longer degenerate (which resets z to 0). That floor is what keeps the schedule honest —
skipping is a compute-efficiency bet, never a verdict.

Where this sits among its siblings (three DIFFERENT mechanisms, one collapse definition):
  * ``curriculum.py`` — STATIC OFFLINE weighting from bench pass@k (before training).
  * ``resample.py`` — POST-rollout: the batch was already sampled; plan which collapsed groups to
    re-draw.
  * ``greso.py`` (this) — PRE-rollout: don't sample the predicted-collapsed prompt in the first place.
The zero-variance definition itself lives in exactly ONE place — ``dapo.is_degenerate_group`` — which
this module lazily imports and delegates to (same single-source-of-truth discipline as
``resample.degenerate_group_indices``).

Corrections baked in from the citation vet (authoritative):
  * z is keyed by a STABLE task identity (``task_id`` — the task's persistent name), never a per-run
    id, so the rolling history survives across epochs and process restarts (``to_dict``/``from_dict``).
  * ``invalidate(task_id)`` clears a task's history — REQUIRED whenever a task's verifier or difficulty
    mutates (the old zero-variance streak says nothing about the new task).
  * ``p_e`` is enforced STRICTLY > 0 (and <= 1): ``p_e == 0`` would make ``p_skip == 1`` for any z >= 1
    — permanent abandonment, exactly what the exploration floor forbids. We raise, never clamp.

OFF by default: ``train_grpo`` only calls ``select_tasks`` behind a config gate (integrator-owned);
with the gate off this module is never imported at runtime and task selection is byte-identical to
today. Report-only state on the CPU box — recording/selecting mutates nothing about rewards.

PURE stdlib — imports nothing beyond the standard library at import time (no torch/numpy; the lazy
``dapo`` import is itself pure stdlib). Loads and tests with zero ML deps.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

# Default exploration floor: keep probability per accumulated zero-variance epoch. With p_e = 0.9 a
# task that collapsed 10 epochs straight is still kept with probability 0.9**10 ~= 0.35 — GRESO skips
# aggressively only after a LONG degenerate streak, and never with certainty.
DEFAULT_P_E: float = 0.9


def _check_p_e(p_e: float) -> float:
    """Validate the exploration floor: p_e must be in (0, 1], STRICTLY positive. Raise, never clamp.

    p_e <= 0 would make p_skip = 1 - p_e**z equal 1 for any z >= 1 — permanent abandonment of a task
    the verifier might now find informative. p_e > 1 would make p_skip negative (nonsense probability).
    Both are config bugs the operator must see loudly."""
    p = float(p_e)
    if p <= 0.0:
        raise ValueError(f"GRESO p_e must be strictly > 0 (exploration floor); got {p_e!r}. "
                         "p_e == 0 abandons tasks permanently, which the floor exists to forbid.")
    if p > 1.0:
        raise ValueError(f"GRESO p_e must be <= 1 (it is a per-epoch keep probability); got {p_e!r}.")
    return p


def skip_probability(z: int, p_e: float = DEFAULT_P_E) -> float:
    """GRESO skip probability ``p_skip = 1 - p_e**z`` for a task with zero-variance run-length ``z``.

    z <= 0 (fresh or recently-informative task) -> 0.0: never skip a task whose last group had signal.
    Monotone non-decreasing in z; bounded strictly below 1 for every finite z because p_e > 0 (the
    exploration floor). Raises ValueError on p_e outside (0, 1]."""
    p = _check_p_e(p_e)
    zi = int(z)
    if zi <= 0:
        return 0.0
    return 1.0 - p ** zi


class GresoHistory:
    """Per-task rolling count of CONSECUTIVE zero-variance epochs, keyed by stable ``task_id``.

    ``record(task_id, rewards)`` feeds one epoch's GRPO group reward vector for the task; whether the
    group collapsed is decided EXCLUSIVELY by ``dapo.is_degenerate_group`` (lazily imported so the
    collapse definition has a single owner and stays monkeypatch-visible). A degenerate group
    increments z; a non-degenerate (informative) group RESETS z to 0 — GRESO's streak is consecutive,
    not cumulative. ``invalidate(task_id)`` drops a task's history entirely (call it when the task's
    verifier or difficulty mutates). ``to_dict``/``from_dict`` round-trip the state as a plain
    json-serializable dict for the persistent store."""

    def __init__(self) -> None:
        self._z: Dict[str, int] = {}
        # Persistent count of pre-rollout selection draws made against this history. Selection RNG
        # is salted with this counter (train_grpo.greso_select) so EVERY run draws fresh randomness:
        # reusing one fixed seed per run would replay the identical uniform u forever, turning the
        # probabilistic skip into a permanent verdict once p_skip crosses u — exactly the permanent
        # abandonment the exploration floor forbids (Batch-10 review fix).
        self._n_draws: int = 0

    def record(self, task_id: str, rewards: Sequence[float], eps: float = 1e-6) -> int:
        """Feed one epoch's reward group for ``task_id``; return the updated z.

        Delegates the collapse decision to ``dapo.is_degenerate_group`` (lazy import — single source
        of truth for what "zero variance" means, shared with resample.py). Degenerate -> z += 1;
        informative -> z = 0."""
        from forgeloop.training import dapo  # lazy: reuse the ONE collapse definition, keep import pure

        return self.record_epoch(task_id, dapo.is_degenerate_group(rewards, eps))

    def record_epoch(self, task_id: str, degenerate: bool) -> int:
        """Feed ONE epoch-level collapse verdict for ``task_id``; return the updated z.

        This is the primitive ``record`` delegates to. Callers that observe MANY groups for one
        task within a single run (train_grpo's reward func fires once per training batch) MUST
        aggregate them to ONE verdict per run (see ``epoch_verdict``) and call this once — the
        GRESO spec's z counts consecutive zero-variance EPOCHS, not training steps; recording per
        step would inflate z by the number of batches and over-skip massively (Batch-10 review
        fix)."""
        if degenerate:
            self._z[task_id] = self._z.get(task_id, 0) + 1
        else:
            self._z[task_id] = 0
        return self._z[task_id]

    @property
    def n_draws(self) -> int:
        """Total pre-rollout selection draws recorded against this history (see ``bump_draws``)."""
        return self._n_draws

    def bump_draws(self) -> int:
        """Increment and return the persistent draw counter (one bump per selection run).

        The caller mixes the returned value into its RNG seed so consecutive runs draw INDEPENDENT
        uniforms — the exploration-floor guarantee (keep probability p_e**z > 0 per epoch) only
        holds under fresh draws. Persisted via ``to_dict`` so it survives process restarts; a
        SKIPPED run must still persist the bumped counter (it records no rewards, but the draw
        happened)."""
        self._n_draws += 1
        return self._n_draws

    def z(self, task_id: str) -> int:
        """Current consecutive zero-variance run-length for ``task_id`` (0 when never seen)."""
        return self._z.get(task_id, 0)

    def invalidate(self, task_id: str) -> None:
        """Forget ``task_id``'s history entirely (z back to the never-seen 0).

        REQUIRED whenever the task's verifier or difficulty mutates: the accumulated streak described
        the OLD task, and carrying it over would wrongly suppress rollouts of the new one. Idempotent —
        invalidating an unknown task is a no-op."""
        self._z.pop(task_id, None)

    def to_dict(self) -> Dict:
        """Plain json-serializable snapshot of the state (for the persistent store)."""
        return {"z": dict(self._z), "n_draws": self._n_draws}

    @classmethod
    def from_dict(cls, d: Dict) -> "GresoHistory":
        """Rebuild a history from a ``to_dict`` snapshot. Tolerates a missing/empty payload AND a
        corrupt store (non-int z values / counter are skipped, never raised on): the history is a
        disposable efficiency hint — restoring it must never be able to block training."""
        h = cls()
        for task_id, z in ((d or {}).get("z") or {}).items():
            try:
                h._z[str(task_id)] = int(z)
            except (TypeError, ValueError):
                continue  # corrupt entry — drop it (fresh z=0 just means "never skip", the safe default)
        try:
            h._n_draws = int((d or {}).get("n_draws", 0))
        except (TypeError, ValueError):
            h._n_draws = 0
        return h


def epoch_verdict(group_verdicts: Sequence[bool]) -> bool:
    """Fold MANY per-group collapse verdicts from ONE training run into the single epoch-level
    verdict ``GresoHistory.record_epoch`` expects.

    train_grpo's reward func runs once per training batch, so a single run observes many GRPO
    groups for the SAME task; the GRESO spec's z counts consecutive zero-variance EPOCHS, so those
    verdicts must reduce to one. Rule: the run's epoch is degenerate iff it produced at least one
    group AND every group collapsed. Deliberately conservative (all, not majority): one informative
    group is real learning signal, so the streak resets — under-skipping is the safe error, and it
    mirrors record()'s own reset-on-informative semantics. Empty input -> False (no evidence of
    collapse is not collapse)."""
    vs = [bool(v) for v in group_verdicts]
    return bool(vs) and all(vs)


def select_tasks(task_ids: Sequence[str],
                 history: GresoHistory,
                 p_e: float = DEFAULT_P_E,
                 seed: Optional[int] = None) -> Tuple[List[str], List[str], Dict]:
    """Pre-rollout GRESO selection: probabilistically skip tasks with long zero-variance streaks.

    For each task (input order preserved) draw u ~ Uniform[0,1) from a DETERMINISTIC seeded
    ``random.Random(seed)`` and skip when ``u < p_skip = 1 - p_e**z``. A task with z == 0 has
    p_skip == 0 and is ALWAYS kept; because p_e > 0 every task's keep probability ``p_e**z`` is
    strictly positive, so over repeated epochs every task is eventually revisited (the exploration
    floor). ``p_e`` outside (0, 1] raises ValueError.

    Returns ``(kept, skipped, report)`` where kept/skipped are NEW lists partitioning ``task_ids`` in
    input order, and ``report`` is a json-serializable dict::

        {
          "n_tasks": <int>, "n_kept": <int>, "n_skipped": <int>,
          "p_e": <float>, "seed": <seed or None>,
          "per_task": [ {"task_id", "z", "p_skip", "skipped"}, ... ]   # input order
        }

    Deterministic under a fixed seed (same inputs -> byte-identical outputs). Report-only: mutates
    neither the history nor any reward; the caller records outcomes AFTER rollout via
    ``history.record``. Duplicate task_ids are each drawn independently (they share one z)."""
    p = _check_p_e(p_e)
    rng = random.Random(seed)
    kept: List[str] = []
    skipped: List[str] = []
    per_task: List[Dict] = []
    for task_id in task_ids:
        z = history.z(task_id)
        p_skip = 0.0 if z <= 0 else 1.0 - p ** z
        skip = p_skip > 0.0 and rng.random() < p_skip
        (skipped if skip else kept).append(task_id)
        per_task.append({"task_id": task_id, "z": z, "p_skip": p_skip, "skipped": skip})
    report = {
        "n_tasks": len(per_task),
        "n_kept": len(kept),
        "n_skipped": len(skipped),
        "p_e": p,
        "seed": seed,
        "per_task": per_task,
    }
    return kept, skipped, report
