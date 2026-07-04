"""Prioritized experience replay from the harvested store (RLEP, arxiv 2507.07451).

**reward = reality — and so is the replay priority.** RLEP (Reinforcement Learning with Experience
replay) warm-starts / stabilizes RL by replaying high-value PAST experiences more often. ForgeLoop
already harvests those experiences for free: every winning row in `dataset/sft.jsonl` is a REAL
verified pass, and `dpo.jsonl` / `repair.jsonl` record solutions that a REAL failure preceded (a
harder-won fix). This module reads those real outcomes off disk and turns them into a PRIORITIZED
sampling buffer for an RL warm-start. **No model scores value.** Every priority term is read from
the harvested row's own fields — a real pass verdict, the harvested difficulty (a solution that
followed a real failure), and recency (later-harvested == fresher). It invents nothing.

Anchoring (mirrors forgeloop/training/reward_dense.py's discipline): the priority is a RANKING
weight for *sampling*, never a reward added to the RL objective — so it cannot rival end-to-end
correctness. It only decides how OFTEN a real, already-verified experience is replayed; the RL
reward each replayed experience earns still comes from re-executing the real verifier. The verified
pass term is the dominant, anchoring term, so a plain unverified row can never out-prioritize a
verified-pass row (see `replay_priority`).

Complementary to forgeloop/training/dataset_filter.py: that module DROPS bad rows (dedup / reward
hacks / per-task caps) to clean the harvest; this module RANKS the survivors by replay value. They
compose — dedup first (optionally, here via Upgrade-4 `sig_dedup` if present, else the local key),
then prioritize.

PURE stdlib (only `math`). Imports NO torch/numpy — loads and runs in a bare orchestration env, and
is subprocess-purity-tested (tests/test_replay.py). Any optional dependency (the on-disk
`sig_dedup`) is imported LAZILY and degrades gracefully when absent.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

# The harvested JSONL streams (see forgeloop/storage/store.py::export_datasets), in the order we
# read + concatenate them into one replay pool. Each carries a `kind` field ("sft"/"dpo"/"repair")
# so a row's provenance survives the merge and `replay_priority` can read difficulty off it.
_SOURCE_FILES = ("sft.jsonl", "dpo.jsonl", "repair.jsonl")

# --- Priority weights (all read off the row; none invented) --------------------------------------
#
# priority(row) = w_verified*verified            (1.0 iff this row is a REAL verified pass)
#               + w_difficulty*difficulty        (row solved AFTER a real failure == harder-won)
#               + w_recency*recency              (later-harvested == fresher, in [0, 1])
#               + _BASE                          (a small floor so every harvested row is replayable)
#
# The verified term DOMINATES (w_verified is the largest) so the ordering invariant holds: a
# verified-pass row (sft, or a repair whose fix passed) always out-prioritizes an otherwise-equal
# bare/unverified row. Difficulty and recency are strictly smaller nudges that break ties among
# rows of the same verified status — never enough to lift an unverified row above a verified one.
_DEFAULT_WEIGHTS = {
    "verified": 1.0,     # anchoring term: a real pass verdict (the dominant signal)
    "difficulty": 0.5,   # harder-won: the solution followed a real failure on the same task
    "recency": 0.25,     # fresher experience (later harvest index) replayed a little more
}
# A small positive floor so even a row with none of the above signals still has nonzero priority
# (every harvested experience is at least replayable). Kept well below any single weight.
_BASE = 0.1


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank/undecodable lines. Missing -> [].

    Mirrors forgeloop/training/format.py::_read_jsonl (same tolerant contract) so replay reads the
    harvest exactly as the formatter does. Never raises on a missing/corrupt file."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict] = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _is_verified_pass(row: dict) -> bool:
    """True iff this harvested row represents a REAL verified pass, read off the row's own fields.

    Grounded in how store.py harvests (never guessed):
      * kind == "sft": store.export_datasets writes an SFT row ONLY from `passing[0]` — the winning
        trajectory. Its existence IS a real pass verdict.
      * kind == "repair": a repair row carries `fixed_passed` — True iff the *following* attempt's
        real verdict was "passed". A repair whose fix actually verified is a verified pass.
      * kind == "dpo": the `chosen` side is the passing attempt, but the row itself is a preference
        pair, not a standalone verified completion — we credit its difficulty (below), not a
        standalone verified-pass here. (Its chosen patch is already captured by the sft row.)
    A bare row with no recognizable pass evidence -> False (make no assumption)."""
    kind = row.get("kind")
    if kind == "sft":
        return True
    if kind == "repair":
        return bool(row.get("fixed_passed"))
    # An sft-shaped row harvested without an explicit kind but carrying a completion+patch is, by
    # store.py's contract, a winning row too. Only credit this when BOTH are present and non-empty
    # so we never over-credit a partial/preference row that merely happens to lack `kind`.
    if kind is None and (row.get("completion") and row.get("patch")):
        return True
    return False


def _difficulty(row: dict) -> float:
    """A harder-won solution scores higher — read off harvested evidence that a REAL failure
    preceded the solution. Returns a value in [0, 1]; 0.0 means no harder-won evidence.

    Grounded signals (none invented):
      * kind == "repair": the fix was authored in direct response to a real verifier error
        (`verifier_error` / `failure_type` are present by construction). A repair that then PASSED
        (`fixed_passed`) is the hardest-won — it recovered from a real failure to a real pass.
      * kind == "dpo": a preference pair exists only when the SAME task produced BOTH a passing and
        a failing attempt (store.py writes dpo.jsonl iff `passing and failing`). The presence of
        `rejected_failure_type` is harvested proof the win was contested — harder-won than a task
        solved first try.
      * kind == "sft": a winning trajectory that itself took MORE THAN ONE attempt (recorded, when
        available, as `attempts`/`n_attempts`) was harder-won than a first-try pass.
    Every branch reads a real field; a first-try, uncontested pass scores 0.0 here."""
    kind = row.get("kind")
    if kind == "repair":
        # Recovered from a real failure. A verified recovery is worth the full difficulty credit;
        # an unverified repair attempt still followed a real failure -> partial credit.
        return 1.0 if row.get("fixed_passed") else 0.5
    if kind == "dpo":
        # A contested win (both a pass and a fail were harvested for this task).
        return 1.0 if row.get("rejected_failure_type") else 0.75
    # sft / unknown: credit multi-attempt wins when the harvest recorded the attempt count.
    n = row.get("attempts", row.get("n_attempts"))
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    if n is not None and n > 1:
        # More attempts == harder-won. Saturating map: 2 attempts -> 0.5, many -> ~1.0. Read off the
        # harvested count, never invented; a first-try pass (n<=1) stays 0.0.
        return min(1.0, (n - 1) / 4.0)
    return 0.0


def _recency(now_index: Optional[int], row_index: Optional[int]) -> float:
    """Fresher (later-harvested) experience scores higher. Returns a value in [0, 1].

    `row_index` is the row's 0-based position in the concatenated harvest (append order == harvest
    order in store.py's `_append_jsonl`, so a larger index is a more recent experience). `now_index`
    is the index of the most recent row (typically total-1). recency = (row_index+1)/(now_index+1),
    so the newest row -> 1.0 and the oldest -> ~1/N. Degrades to 0.0 (a constant, no recency
    preference) when either index is missing — a caller that doesn't track order still gets a valid
    priority dominated by the verified/difficulty terms."""
    if now_index is None or row_index is None:
        return 0.0
    denom = now_index + 1
    if denom <= 0:
        return 0.0
    r = (row_index + 1) / denom
    if r < 0.0:
        return 0.0
    if r > 1.0:
        return 1.0
    return r


def replay_priority(row: dict, now_index: Optional[int] = None,
                    weights: Optional[dict] = None) -> float:
    """A NON-NEGATIVE replay priority for a harvested row, from REAL signals only.

    Priority is a weighted sum of three grounded terms plus a small floor:

      * verified  (weight `verified`, default 1.0 — the DOMINANT/anchoring term): 1.0 iff the row is
        a REAL verified pass (`_is_verified_pass`: an sft winning row, or a repair whose fix passed),
        else 0.0. Because this weight is the largest, a verified-pass row always out-prioritizes an
        otherwise-equal unverified row — the ordering invariant.
      * difficulty (weight `difficulty`, default 0.5): how hard-won the solution was, read off the
        harvest (`_difficulty`) — a repair/dpo solution that followed a real failure, or a
        multi-attempt sft win, scores higher than a first-try pass. Strictly a tie-breaker: smaller
        than `verified`, so it cannot lift an unverified row above a verified one.
      * recency (weight `recency`, default 0.25): later-harvested == fresher (`_recency` over the
        row's append-order index vs `now_index`). The smallest term — breaks ties among same-status
        rows toward fresher experience.

    `row["_replay_index"]`, if present (set by build_replay_buffer during the merge), supplies the
    recency index; otherwise recency contributes 0.0. `weights` overrides `_DEFAULT_WEIGHTS`
    per-key (missing keys fall back to the default). The result is clamped to be non-negative, so a
    caller passing pathological negative weights can never produce a negative priority."""
    w = dict(_DEFAULT_WEIGHTS)
    if weights:
        w.update({k: v for k, v in weights.items() if k in _DEFAULT_WEIGHTS})

    verified = 1.0 if _is_verified_pass(row) else 0.0
    difficulty = _difficulty(row)
    recency = _recency(now_index, row.get("_replay_index"))

    priority = (_BASE
                + w["verified"] * verified
                + w["difficulty"] * difficulty
                + w["recency"] * recency)
    return priority if priority > 0.0 else 0.0


def _maybe_dedup(rows: list[dict]) -> list[dict]:
    """Optionally collapse duplicate experiences before prioritizing. Degrades gracefully.

    Prefers Upgrade-4's on-disk `sig_dedup` (a semantic/normalized-signature dedup) if it is present
    in forgeloop.training.dataset_filter — imported LAZILY so this module never hard-depends on it.
    If `sig_dedup` is absent (as it is today), falls back to the always-present order-preserving
    `dedup_rows` keyed on (task_id, kind, patch/completion). If dataset_filter itself is somehow
    unimportable, returns the rows unchanged (never raises). Dedup keeps the FIRST occurrence, so
    the earliest (and, by our recency convention, oldest) copy survives — priority then re-ranks."""
    try:
        from forgeloop.training import dataset_filter as _df
    except Exception:  # noqa: BLE001 — dedup is best-effort; a missing module must not break replay
        return rows

    # Upgrade-4: prefer the on-disk MinHash NEAR-dup detector, keyed on each row's EXECUTED
    # per-check signature (falling back to patch text via exec_signature_key). Lazy import so replay
    # never hard-depends on it; any failure degrades to the legacy paths below. Keeps the FIRST
    # occurrence (oldest, by our recency convention), so priority then re-ranks the survivors.
    try:
        from forgeloop.training import sig_dedup as _sig_dedup_mod
    except Exception:  # noqa: BLE001 — optional dep; missing module must not break replay
        _sig_dedup_mod = None
    if _sig_dedup_mod is not None:
        try:
            kept, _dropped = _sig_dedup_mod.dedup_by_minhash(
                rows, key=_sig_dedup_mod.exec_signature_key, threshold=0.8)
            return kept
        except Exception:  # noqa: BLE001 — never let the optional dep's failure break the buffer
            pass

    sig_dedup = getattr(_df, "sig_dedup", None)
    if callable(sig_dedup):
        try:
            result = sig_dedup(rows)
        except Exception:  # noqa: BLE001 — never let an optional dep's failure break the buffer
            result = None
        if result is not None:
            # Tolerate either a bare list or a (kept, dropped) tuple, matching dataset_filter's
            # existing (kept, dropped) convention.
            if isinstance(result, tuple) and result:
                return list(result[0])
            if isinstance(result, list):
                return result

    dedup_rows = getattr(_df, "dedup_rows", None)
    if callable(dedup_rows):
        def _key(r: dict) -> tuple:
            body = r.get("patch") or r.get("completion") or r.get("fixed_patch") or ""
            return (r.get("task_id"), r.get("kind"), body)

        try:
            kept, _dropped = dedup_rows(rows, _key)
            return kept
        except Exception:  # noqa: BLE001
            return rows
    return rows


def _load_harvest(dataset_dir: Path) -> tuple[list[dict], list[str]]:
    """Read every source JSONL under `dataset_dir`, tag each row with its `kind` (from the filename
    if the row lacks one) and its append-order `_replay_index`, and return (rows, source_files).

    `source_files` lists only the files that actually existed and yielded at least one row (for the
    dry-run's provenance). The `_replay_index` is assigned across the CONCATENATED stream in read
    order so recency is a single global ordering over the whole harvest."""
    rows: list[dict] = []
    sources: list[str] = []
    for fname in _SOURCE_FILES:
        frows = _read_jsonl(dataset_dir / fname)
        if not frows:
            continue
        kind_from_file = fname[:-len(".jsonl")]  # "sft.jsonl" -> "sft"
        for r in frows:
            if r.get("kind") is None:
                r["kind"] = kind_from_file
            rows.append(r)
        sources.append(fname)

    for i, r in enumerate(rows):
        r["_replay_index"] = i
    return rows, sources


def _priority_stats(priorities: list[float]) -> dict:
    """min / max / mean / total over a list of priorities. Empty -> all zeros (no division)."""
    if not priorities:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "total": 0.0}
    total = math.fsum(priorities)
    return {
        "min": min(priorities),
        "max": max(priorities),
        "mean": total / len(priorities),
        "total": total,
    }


def build_replay_buffer(dataset_dir=None, alpha: float = 1.0,
                        dedup: bool = False) -> dict:
    """Read the harvested JSONL(s), score each row, and emit a PRIORITIZED replay buffer.

    Returns::

        {
          "buffer": [ {task_id, language, kind, replay_index, priority, prob}, ... ],  # highest prob first
          "total": <int>,                 # number of rows in the buffer
          "alpha": <float>,               # the sharpening exponent used
          "dedup": <bool>,
          "priority_stats": {min, max, mean, total},   # over the RAW priorities
          "source_files": [ ... ],        # harvest files that contributed rows
        }

    Sampling distribution (Prioritized Experience Replay, Schaul 2015; used here for the RLEP
    warm-start): each row's sampling probability is ``prob_i = priority_i**alpha / sum_j
    priority_j**alpha``.
      * ``alpha == 0`` -> every ``priority**0 == 1`` -> a UNIFORM distribution (priority ignored).
      * larger ``alpha`` -> SHARPER prioritization (high-priority rows dominate).
    Probabilities always sum to 1 (guarded: an all-zero priority pool falls back to uniform so the
    distribution is still valid). Each buffer entry carries a light row-REFERENCE (task_id,
    language, kind, replay_index) plus its raw ``priority`` and normalized ``prob`` — enough for a
    warm-start sampler to weight replay without duplicating the (large) patch/completion text; the
    full row is re-read from disk by index when actually replayed.

    Never raises on a missing dataset dir -> returns an empty buffer (total 0, empty stats). `alpha`
    is clamped to be non-negative."""
    from forgeloop.config import DATASET_DIR

    dataset_dir = Path(dataset_dir) if dataset_dir is not None else DATASET_DIR
    if alpha < 0.0:
        alpha = 0.0

    rows: list[dict] = []
    sources: list[str] = []
    if dataset_dir.exists():
        rows, sources = _load_harvest(dataset_dir)
        if dedup and rows:
            rows = _maybe_dedup(rows)
            # Re-index after dedup so recency stays a dense 0..N-1 ordering over the survivors.
            for i, r in enumerate(rows):
                r["_replay_index"] = i

    if not rows:
        return {
            "buffer": [],
            "total": 0,
            "alpha": alpha,
            "dedup": dedup,
            "priority_stats": _priority_stats([]),
            "source_files": sources,
        }

    now_index = len(rows) - 1
    priorities = [replay_priority(r, now_index=now_index) for r in rows]

    # priority**alpha, then L1-normalize into a sampling distribution. alpha==0 -> all ones ->
    # uniform. If every weight is 0 (only possible with pathological weights), fall back to uniform
    # so `prob` is always a valid distribution that sums to 1.
    weighted = [p ** alpha for p in priorities]
    total_w = math.fsum(weighted)
    if total_w <= 0.0:
        probs = [1.0 / len(rows)] * len(rows)
    else:
        probs = [w / total_w for w in weighted]

    entries = []
    for r, pr, prob in zip(rows, priorities, probs):
        entries.append({
            "task_id": r.get("task_id"),
            "language": r.get("language"),
            "kind": r.get("kind"),
            "replay_index": r.get("_replay_index"),
            "priority": pr,
            "prob": prob,
        })
    # Highest-probability experiences first (stable — ties keep harvest order).
    entries.sort(key=lambda e: e["prob"], reverse=True)

    return {
        "buffer": entries,
        "total": len(entries),
        "alpha": alpha,
        "dedup": dedup,
        "priority_stats": _priority_stats(priorities),
        "source_files": sources,
    }


def replay_dry_run(cfg, dataset_dir=None) -> dict:
    """Torch-free replay PLAN — mirrors train_lora.dry_run / correction.correction_dry_run.

    Reads `alpha` (and, when set, the dedup toggle) off the TrainConfig-like `cfg`, builds the
    buffer offline, and returns a compact plan. `cfg` may be any object exposing `replay_alpha`
    (and optionally `replay_file` / `replay_dedup`); missing attributes fall back to sensible
    defaults so a bare cfg still yields a valid plan. Imports nothing heavy — safe on the CPU box
    and as a CLI dry-run.

    Returns {mode:"replay-dry-run", buffer_size, alpha, dedup, priority_stats:{min,max,mean},
    source_files, dataset_dir}."""
    alpha = float(getattr(cfg, "replay_alpha", 1.0)) if cfg is not None else 1.0
    dedup = bool(getattr(cfg, "replay_dedup", False)) if cfg is not None else False

    # Resolve the dataset dir: explicit arg wins; else a cfg.replay_file may point at either the
    # harvested dir OR a file inside it (we take the containing dir); else the package default.
    resolved_dir = dataset_dir
    if resolved_dir is None and cfg is not None:
        rf = getattr(cfg, "replay_file", None)
        if rf:
            p = Path(rf)
            resolved_dir = p if p.is_dir() else p.parent

    result = build_replay_buffer(dataset_dir=resolved_dir, alpha=alpha, dedup=dedup)
    stats = result["priority_stats"]
    from forgeloop.config import DATASET_DIR
    shown_dir = Path(resolved_dir) if resolved_dir is not None else DATASET_DIR
    return {
        "mode": "replay-dry-run",
        "buffer_size": result["total"],
        "alpha": alpha,
        "dedup": dedup,
        "priority_stats": {"min": stats["min"], "max": stats["max"], "mean": stats["mean"]},
        "source_files": result["source_files"],
        "dataset_dir": str(shown_dir),
    }
