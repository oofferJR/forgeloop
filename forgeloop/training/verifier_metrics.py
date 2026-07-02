"""Calibration + ranking metrics for the trained verifier (ORM) — **pure stdlib**.

The ORM in forgeloop/training/train_verifier.py predicts P(the real verifier passes) for a candidate
patch. Before we let that prediction influence best-of-N selection we must know how much to TRUST it,
and the honest way to measure trust is to compare the ORM's scores against the REAL executed pass/fail
labels it was supposed to predict (reward = reality — the label is always the real verdict, never a
model's opinion). This module holds the three measurements that gate + temper that trust:

  * auc(labels, scores)        -- ROC-AUC via the rank-sum (Mann-Whitney U) identity: 1.0 = the ORM
                                  ranks every real-pass above every real-fail; ~0.5 = uninformative;
                                  <0.5 = anti-correlated. This is the discrimination the ORM buys us.
  * ece(labels, scores, bins)  -- Expected Calibration Error: are the probabilities honest? 0.0 = a
                                  bucket the ORM calls "0.8" really passes 80% of the time; a large
                                  value = an over/under-confident ranker we should distrust.
  * lcb(score, uncertainty, beta) -- pessimistic lower-confidence bound = score - beta*uncertainty.
                                  Naive best-of-N degrades as N grows (reward hacking: the ranker's
                                  most extreme score is the most likely to be a fluke). Ranking by the
                                  LCB instead of the raw score prefers confident-and-high over
                                  high-but-uncertain (From Curiosity to Caution, 2604.04648).
  * kendall_tau(a, b)          -- optional rank-correlation sanity check between two orderings.

Everything here is deterministic and dependency-free (the `math` module only): no numpy, no torch.
That is deliberate — these functions are called from train_verifier (which harvests labels with no
ML deps in the dataset path) and from eval_gate (which must decide whether to trust an ORM without
loading it), and they are unit-tested offline with zero ML deps installed.
"""
from __future__ import annotations

import math
from typing import Sequence

Number = float


def _clip01(x: float) -> float:
    """Clamp a probability into [0, 1] so a stray logit->prob rounding can't break binning."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def auc(labels: Sequence[int], scores: Sequence[Number]) -> float:
    """ROC-AUC = P(score of a random positive > score of a random negative).

    Computed via the rank-sum identity (equivalent to the Mann-Whitney U statistic), which handles
    ties correctly by averaging ranks — no sorting-into-a-curve or trapezoid integration needed:

        AUC = (sum_of_ranks_of_positives - n_pos*(n_pos+1)/2) / (n_pos * n_neg)

    `labels` are the REAL executed verdicts (1 = the verifier passed, 0 = it failed); `scores` are the
    ORM's predicted P(pass). Returns:
        1.0  -> every positive scored above every negative (perfect ranking),
        0.5  -> uninformative / random ordering,
        0.0  -> perfectly anti-correlated.
    Degenerate case (all labels the same class) -> 0.5: there is no ranking to measure, so we report
    "no information" rather than raise, which keeps the calibration gate simple.
    """
    if len(labels) != len(scores):
        raise ValueError(f"auc: labels/scores length mismatch ({len(labels)} vs {len(scores)})")
    n = len(labels)
    if n == 0:
        return 0.5
    pos = [i for i, y in enumerate(labels) if int(y) == 1]
    neg = [i for i, y in enumerate(labels) if int(y) != 1]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5  # only one class present -> nothing to discriminate

    # Rank scores 1..n; tied scores share the average of the ranks they'd occupy.
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        # positions i..j (0-based) => 1-based ranks (i+1)..(j+1); average them
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    sum_ranks_pos = sum(ranks[i] for i in pos)
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def ece(labels: Sequence[int], scores: Sequence[Number], bins: int = 10) -> float:
    """Expected Calibration Error over `bins` equal-width probability buckets in [0, 1].

    For each bucket b: |accuracy(b) - confidence(b)| weighted by the fraction of samples in b, where
    accuracy(b) is the real pass-rate of samples whose predicted P(pass) lands in b and confidence(b)
    is the mean predicted P(pass) in b. Summed over buckets:

        ECE = sum_b (|b| / N) * |acc(b) - conf(b)|

    0.0  -> perfectly calibrated (a "0.7" bucket really passes 70% of the time).
    Large -> over- or under-confident probabilities we should not trust for pessimistic ranking.
    Empty input -> 0.0 (nothing to be miscalibrated about).
    """
    if len(labels) != len(scores):
        raise ValueError(f"ece: labels/scores length mismatch ({len(labels)} vs {len(scores)})")
    n = len(labels)
    if n == 0:
        return 0.0
    bins = max(1, int(bins))

    bin_sum_conf = [0.0] * bins   # sum of predicted probs in the bucket
    bin_sum_acc = [0.0] * bins    # sum of real labels (=count of real passes) in the bucket
    bin_count = [0] * bins

    for y, s in zip(labels, scores):
        p = _clip01(float(s))
        # p==1.0 belongs in the last bucket, not an out-of-range bins-index.
        idx = min(bins - 1, int(p * bins))
        bin_sum_conf[idx] += p
        bin_sum_acc[idx] += 1.0 if int(y) == 1 else 0.0
        bin_count[idx] += 1

    total = 0.0
    for b in range(bins):
        c = bin_count[b]
        if c == 0:
            continue
        conf = bin_sum_conf[b] / c
        acc = bin_sum_acc[b] / c
        total += (c / n) * abs(acc - conf)
    return total


def lcb(score: float, uncertainty: float, beta: float = 1.0) -> float:
    """Pessimistic lower-confidence bound on an ORM score: `score - beta * uncertainty`.

    Ranking best-of-N candidates by this instead of the raw `score` implements the pessimism that
    keeps best-of-N from degrading as N grows: a high score backed by high uncertainty is discounted
    below a slightly-lower score the ORM is confident about. `beta` sets how paranoid we are (0 = trust
    the raw score, larger = more pessimistic). `uncertainty` is clamped to >=0 so a negative estimate
    can never *raise* a score.
    """
    u = uncertainty if uncertainty > 0.0 else 0.0
    return float(score) - float(beta) * u


def kendall_tau(a: Sequence[Number], b: Sequence[Number]) -> float:
    """Kendall's tau-a rank correlation between two same-length orderings (concordant pairs).

    tau = (concordant - discordant) / total_pairs, in [-1, 1]: +1 identical order, -1 reversed,
    0 uncorrelated. Ties (in either sequence) contribute 0 to the numerator. Fewer than 2 elements
    -> 0.0 (no pair to compare). Handy as a cheap sanity check that the ORM's ordering tracks the
    real-verdict ordering, alongside AUC.
    """
    if len(a) != len(b):
        raise ValueError(f"kendall_tau: length mismatch ({len(a)} vs {len(b)})")
    n = len(a)
    if n < 2:
        return 0.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            s = da * db
            if s > 0:
                concordant += 1
            elif s < 0:
                discordant += 1
            # s == 0 (a tie in either sequence) contributes nothing
    total = n * (n - 1) / 2.0
    return (concordant - discordant) / total
