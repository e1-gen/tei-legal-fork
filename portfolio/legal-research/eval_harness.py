"""
Legal Information Retrieval Evaluation Harness.

Computes Recall@K, MRR, nDCG@K, and paired bootstrap confidence
intervals with clean functional interfaces (ub-mode compliant, CC <= 6).
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def recall_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    """Compute multi-positive Recall@K."""
    if not gold:
        return 0.0
    cutoff = retrieved[:k]
    hits = sum(1 for doc in cutoff if doc in gold)
    return hits / float(len(gold))


def mean_reciprocal_rank(retrieved: Sequence[str], gold: set[str]) -> float:
    """Compute Reciprocal Rank for the first relevant document."""
    if not gold:
        return 0.0
    for idx, doc in enumerate(retrieved, start=1):
        if doc in gold:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    """Compute normalized Discounted Cumulative Gain at K with binary relevance."""
    if not gold:
        return 0.0
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = 1.0 if doc in gold else 0.0
        if rel > 0.0:
            dcg += rel / math.log2(i + 1.0)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 20261023,
) -> tuple[float, list[float]]:
    """Compute 95% paired bootstrap confidence interval for mean(B - A)."""
    n = len(scores_a)
    if n == 0 or len(scores_b) != n:
        return (0.0, [0.0, 0.0])

    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    point_est = sum(diffs) / float(n)

    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        bootstrap_means.append(sum(sample) / float(n))

    bootstrap_means.sort()
    low_idx = int(0.025 * n_resamples)
    high_idx = int(0.975 * n_resamples)
    ci95 = [bootstrap_means[low_idx], bootstrap_means[high_idx]]
    return (point_est, ci95)


def evaluate_ranking(
    retrieved: Sequence[str],
    gold: set[str],
    k_list: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    """Compute all evaluation metrics for a single query."""
    res = {f"recall_at_{k}": recall_at_k(retrieved, gold, k) for k in k_list}
    res["mrr"] = mean_reciprocal_rank(retrieved, gold)
    res["ndcg_at_10"] = ndcg_at_k(retrieved, gold, 10)
    return res
