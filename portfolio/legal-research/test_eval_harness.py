"""Unit tests for eval_harness.py."""

from pathlib import Path
import sys
import pytest

_RESEARCH_DIR = Path(__file__).resolve().parent
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

from eval_harness import (
    recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    paired_bootstrap_ci,
    evaluate_ranking,
)


def test_recall_at_k():
    gold = {"doc_a", "doc_b", "doc_c"}
    retrieved = ["doc_x", "doc_a", "doc_y", "doc_b", "doc_z"]
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert abs(recall_at_k(retrieved, gold, 2) - 1 / 3) < 1e-6
    assert abs(recall_at_k(retrieved, gold, 4) - 2 / 3) < 1e-6
    assert recall_at_k(retrieved, set(), 5) == 0.0


def test_mrr():
    gold = {"doc_target"}
    assert mean_reciprocal_rank(["doc_target", "doc_b"], gold) == 1.0
    assert mean_reciprocal_rank(["doc_a", "doc_target"], gold) == 0.5
    assert mean_reciprocal_rank(["doc_a", "doc_b", "doc_target"], gold) == 1 / 3
    assert mean_reciprocal_rank(["doc_a", "doc_b"], gold) == 0.0
    assert mean_reciprocal_rank(["doc_a"], set()) == 0.0


def test_ndcg_at_k():
    gold = {"doc_a", "doc_b"}
    # Perfect ranking
    assert abs(ndcg_at_k(["doc_a", "doc_b"], gold, 2) - 1.0) < 1e-6
    # No relevant hits
    assert ndcg_at_k(["doc_x", "doc_y"], gold, 2) == 0.0
    # Empty gold
    assert ndcg_at_k(["doc_a"], set(), 2) == 0.0


def test_paired_bootstrap_ci():
    scores_a = [0.8, 0.7, 0.9, 0.85]
    scores_b = [0.85, 0.75, 0.95, 0.90]  # strictly +0.05
    est, ci = paired_bootstrap_ci(scores_a, scores_b, n_resamples=500, seed=42)
    assert abs(est - 0.05) < 1e-6
    assert abs(ci[0] - 0.05) < 1e-6
    assert abs(ci[1] - 0.05) < 1e-6

    # Empty inputs
    assert paired_bootstrap_ci([], []) == (0.0, [0.0, 0.0])


def test_evaluate_ranking():
    gold = {"d1"}
    retrieved = ["d1", "d2", "d3"]
    metrics = evaluate_ranking(retrieved, gold)
    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_10"] == 1.0
