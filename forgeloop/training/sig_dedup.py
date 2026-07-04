"""Execution-signature MinHash near-duplicate dedup — collapse clone trajectories.

**reward = reality; the judge is the real verifier.** That thesis has a data-quality corollary the
RL/replay literature keeps rediscovering (a companion to forgeloop.training.dataset_filter, which
already drops EXACT duplicates and reward hacks): a replay buffer or SFT set dominated by
NEAR-duplicate trajectories — the *same fix* over and over, differing only in whitespace or a
renamed local — over-weights a handful of behaviors in the gradient. Exact-hash dedup misses these
because a single changed byte defeats it. This module is the complementary NEAR-dup gate.

The signal is grounded in **real artifacts**, never a model or an embedding net:
  - the actual patch bytes the coder emitted, and/or
  - the trajectory's EXECUTED per-check signature (the `(command, passed)` tuples that
    forgeloop.training.reward.RewardResult.per_check carries and
    forgeloop.training.select.best_of_n_signature already clusters on).

MinHash estimates the Jaccard similarity of two items' character-shingle sets in O(num_perm) space,
so a whole buffer can be near-dup-collapsed in one greedy pass with no pairwise text comparison and
no ML dependency.

Design constraints (deliberate, mirroring dataset_filter.py):
  - **Pure standard library.** Only `hashlib`/`zlib`/`re` — importing this module must never drag in
    torch/numpy (there is a subprocess purity test that asserts exactly this). A data-cleaning pass
    must load in a bare orchestration environment.
  - **Deterministic.** Every hash permutation is a fixed `blake2b` salt derived from `(seed, i)`;
    there is no RNG, no wall-clock, no set-iteration-order dependence. The same input yields the
    same MinHash sketch on every run and every machine — a reproducible buffer is a debuggable one.
  - **Order-preserving & additive.** `dedup_by_minhash` keeps the FIRST occurrence and drops later
    near-dups in input order, returning `(kept, dropped)` so the caller can log exactly what was
    removed. Callers that never invoke it get byte-identical behavior.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Iterable, Optional

# Collapse runs of whitespace so trivially-reformatted patches (extra blank lines, trailing spaces,
# CRLF vs LF) normalize to the same shingle set. This is intentionally light: it does NOT strip diff
# markers or code, so two genuinely different patches stay distinct.
_WS = re.compile(r"\s+")

# The single largest 64-bit MinHash slot value — the identity for a per-slot minimum. A shingle set
# that is empty leaves every slot at this sentinel (and two empty sets then compare as identical,
# which is the correct Jaccard of 1.0 for two empty sets — see jaccard_estimate).
_MAX64 = (1 << 64) - 1


def normalize(text: str) -> str:
    """Whitespace-normalize `text` for shingling: collapse all whitespace runs to a single space
    and strip the ends. Deterministic and lossless w.r.t. non-whitespace content."""
    return _WS.sub(" ", str(text)).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    """Character k-shingles of the normalized `text` as a set.

    A k-shingle is every length-k substring (sliding window, step 1). Two texts sharing most of
    their content share most of their shingles, so the Jaccard of their shingle sets is a robust,
    model-free similarity. When the normalized text is shorter than `k`, the whole string is the
    single shingle (so short patches still compare sensibly). Empty text -> empty set.
    """
    if k < 1:
        k = 1
    s = normalize(text)
    if not s:
        return set()
    if len(s) <= k:
        return {s}
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def _perm_min(shingle_set: Iterable[str], salt: bytes) -> int:
    """Minimum blake2b(shingle, salt) over the set for one hash permutation (a single MinHash slot).

    blake2b takes an up-to-16-byte `salt`, which we use as the per-permutation key so each of the
    num_perm permutations is an independent, deterministic hash family with no RNG. We fold the
    16-byte digest down to 64 bits. An empty set yields the _MAX64 sentinel."""
    m = _MAX64
    for sh in shingle_set:
        h = hashlib.blake2b(sh.encode("utf-8"), salt=salt, digest_size=8).digest()
        v = int.from_bytes(h, "big")
        if v < m:
            m = v
    return m


def _salts(num_perm: int, seed: int) -> list[bytes]:
    """Deterministic per-permutation 16-byte salts derived from (seed, i). No randomness."""
    return [
        hashlib.blake2b(f"{seed}:{i}".encode("utf-8"), digest_size=16).digest()
        for i in range(num_perm)
    ]


def minhash(shingle_set: Iterable[str], num_perm: int = 64, seed: int = 0) -> tuple[int, ...]:
    """MinHash sketch of `shingle_set`: a tuple of `num_perm` per-permutation minima.

    Each slot i is min over the set of a distinct deterministic hash (blake2b keyed by a salt derived
    from (seed, i)). The fraction of equal slots between two sketches is an unbiased estimator of the
    Jaccard similarity of the two underlying sets. Deterministic: same input + same (num_perm, seed)
    -> identical tuple on every run/machine. An empty set -> a tuple of `num_perm` _MAX64 sentinels.
    """
    if num_perm < 1:
        num_perm = 1
    sset = set(shingle_set)  # materialize once; iteration order does not affect the min
    return tuple(_perm_min(sset, salt) for salt in _salts(num_perm, seed))


def jaccard_estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Estimated Jaccard similarity = fraction of MinHash slots that are equal.

    Compares over the shorter length if the two sketches differ in num_perm (defensive; callers
    should use one num_perm throughout). Two empty (all-_MAX64) sketches compare as 1.0, the correct
    Jaccard of two empty sets. Returns 0.0 when there are no slots to compare."""
    n = min(len(sig_a), len(sig_b))
    if n == 0:
        return 0.0
    equal = sum(1 for i in range(n) if sig_a[i] == sig_b[i])
    return equal / n


def _text_of_value(val: Any) -> str:
    """Coerce a key VALUE to the string that gets shingled. A tuple/list (e.g. a per-check
    signature) is joined with a record separator so its ELEMENT boundaries survive into the
    shingles; everything else is str()'d. (dedup_by_minhash routes tuple/list keys through exact
    equality instead, so on the MinHash text path this receives a str; the tuple branch is kept for
    direct callers of _text_of and for defensiveness.)"""
    if isinstance(val, (tuple, list)):
        return "\x1e".join(str(x) for x in val)
    return str(val)


def _text_of(item: Any, key: Callable[[Any], Any]) -> str:
    """Coerce `key(item)` to the string that gets shingled (see _text_of_value). Retained as the
    single-call convenience wrapper; dedup_by_minhash computes ``key(item)`` once itself and calls
    _text_of_value directly to avoid re-invoking a possibly-expensive key."""
    return _text_of_value(key(item))


def exec_signature_key(row: Any) -> Any:
    """Convenience key that dedups by REAL execution behavior when available, else by patch text.

    Preference order, most-grounded first:
      1. ``row["per_check"]`` / ``row["signature"]`` — the EXECUTED (command, passed) outcomes
         (forgeloop.training.reward.RewardResult.per_check). Frozen to a sorted tuple of
         ``(str(command), bool(passed))`` so it matches select.best_of_n_signature's clustering key
         and is order-insensitive. Two trajectories that made the SAME checks pass/fail collapse
         even if their patch text differs — dedup by what the verifier actually observed.
      2. ``row["patch"]`` / ``row["completion"]`` / ``row["fixed_patch"]`` — the raw patch bytes,
         when there is no recorded execution signature (today's harvested SFT rows).
      3. the whole row str()'d — last-resort fallback so the key is never empty.

    Non-dict rows (e.g. a bare patch string) are returned as-is. Never raises: a malformed per_check
    falls through to the patch text.
    """
    if not isinstance(row, dict):
        return row
    pc = row.get("per_check")
    if pc is None:
        pc = row.get("signature")
    if pc:
        try:
            frozen = tuple(sorted((str(c), bool(p)) for c, p in pc))
            if frozen:
                return frozen
        except (TypeError, ValueError):
            pass  # malformed signature -> fall back to patch text below
    for field in ("patch", "completion", "fixed_patch"):
        v = row.get(field)
        if v:
            return str(v)
    return str(row)


def _structured_key(val: Any) -> Optional[tuple]:
    """If `val` is a STRUCTURED signature (tuple/list, e.g. the per-check signature
    ``exec_signature_key`` returns), coerce it to a hashable exact-match key; else None.

    A structured per-check signature is a DISCRETE LABEL, not free text: a single boolean flip
    (a check that passed in one trajectory and failed in another) is a *total* semantic difference,
    even though it changes only ~1 char of the joined command string. Char-shingle MinHash would
    keep the Jaccard high and wrongly collapse the two, so such keys must be bucketed by EXACT
    equality instead of fuzzy similarity. Returns a tuple (recursively frozen so nested lists are
    hashable) for tuple/list values; None for everything else (str patch text -> MinHash path)."""
    if not isinstance(val, (tuple, list)):
        return None
    return tuple(_structured_key(x) or x if isinstance(x, (tuple, list)) else x for x in val)


def dedup_by_minhash(items: list, key: Callable[[Any], Any] = lambda x: x,
                     threshold: float = 0.8, num_perm: int = 64, k: int = 5,
                     seed: int = 0) -> tuple[list, list]:
    """Greedy near-duplicate removal by MinHash Jaccard; returns ``(kept, dropped)``.

    Walk `items` in input order. Keep an item unless its estimated MinHash Jaccard with an
    ALREADY-KEPT item is strictly greater than `threshold`, in which case it is a near-dup and goes
    to `dropped`. The FIRST occurrence of each near-dup family is the one kept (stable, order-
    preserving) — mirroring dataset_filter.dedup_rows for the exact-dup case, so the two gates
    compose predictably.

    STRUCTURED vs TEXT keys. MinHash Jaccard is a NEAR-dup gate for free text (patch bytes). But
    when ``key`` yields a STRUCTURED signature (a tuple/list — what ``exec_signature_key`` returns
    for an executed per-check outcome), that value is a discrete LABEL: two trajectories that made
    DIFFERENT checks pass/fail (a single boolean flip) differ TOTALLY even though the joined command
    string barely changes, so fuzzy shingling would wrongly collapse them. Structured keys are
    therefore bucketed by EXACT equality (like dataset_filter.dedup_rows); only ``str`` keys go
    through MinHash. This is decided PER ITEM, so a mixed buffer (some rows carry per_check, others
    fall back to patch text) is handled correctly: a structured key is never near-matched against a
    text key — they live in separate buckets.

    Args:
      key: extracts the content to compare (default: the item itself). Pass ``exec_signature_key``
        to dedup by executed per-check signature (falling back to patch text). A tuple/list key is
        matched EXACTLY; a str key is matched by MinHash Jaccard.
      threshold: keep items with Jaccard <= threshold; drop those strictly above it. Higher
        threshold => stricter "near", so FEWER items are dropped (more kept) — monotone. (Applies to
        the MinHash/text path only; structured keys are always exact-matched regardless of
        threshold.)
      num_perm / k / seed: MinHash sketch size, shingle length, and permutation seed. Defaults match
        the module functions; determinism is guaranteed for any fixed choice.

    Comparison is O(kept) per item for the text path (kept sketches are cached), so worst-case
    O(n^2 * num_perm); structured keys are O(1) set membership. For the buffer/dataset sizes this
    runs on that is trivial and needs no ML deps. Empty input -> ``([], [])``. A threshold >= 1.0
    keeps everything except items whose Jaccard estimate is exactly above 1.0 (impossible), i.e.
    effectively a no-op for the text path; note that byte-identical text items estimate to Jaccard
    1.0 and so are NOT dropped at threshold 1.0 — use ``dataset_filter.dedup_rows`` (or a threshold
    < 1.0) for exact-dup collapse. STRUCTURED keys are always exact-deduped even at threshold 1.0.
    """
    kept: list = []
    dropped: list = []
    kept_sigs: list[tuple[int, ...]] = []  # MinHash sketches of the TEXT-keyed kept items only
    seen_structured: set = set()           # exact structured keys already kept
    for item in items:
        val = key(item)  # compute the key ONCE per item, then dispatch on its shape
        struct = _structured_key(val)
        if struct is not None:
            # Discrete executed-signature label -> exact equality, never fuzzy MinHash.
            if struct in seen_structured:
                dropped.append(item)
            else:
                seen_structured.add(struct)
                kept.append(item)
            continue
        sig = minhash(shingles(_text_of_value(val), k=k), num_perm=num_perm, seed=seed)
        is_dup = False
        for ks in kept_sigs:
            if jaccard_estimate(sig, ks) > threshold:
                is_dup = True
                break
        if is_dup:
            dropped.append(item)
        else:
            kept.append(item)
            kept_sigs.append(sig)
    return kept, dropped
