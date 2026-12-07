from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from retrievallab.eval.metrics import (
    coverage_at_k,
    evaluate_ranking,
    ndcg_at_k,
    recall_at_k,
    top_k_items,
)


def test_perfect_ranking_scores_one():
    ranked = np.array([[0, 1, 2, 3, 4]])
    rel = {0: {0}}
    assert ndcg_at_k(ranked, rel, 5)[0] == 1.0
    assert recall_at_k(ranked, rel, 5)[0] == 1.0


def test_miss_scores_zero():
    ranked = np.array([[1, 2, 3, 4, 0]])
    rel = {0: {0}}
    assert ndcg_at_k(ranked, rel, 4)[0] == 0.0
    assert recall_at_k(ranked, rel, 4)[0] == 0.0


def test_top_k_orders_by_score():
    scores = np.array([[0.1, 0.9, 0.5]])
    assert top_k_items(scores, 2).tolist() == [[1, 2]]


def test_train_items_are_masked():
    scores = np.array([[10.0, 1.0, 0.0]])
    train = sp.csr_matrix(np.array([[1, 0, 0]]))
    out = evaluate_ranking(scores, train, {0: 1}, k=1)
    assert out["ranked"][0].tolist() == [1]


def test_coverage():
    ranked = np.array([[0, 1], [1, 2]])
    assert coverage_at_k(ranked, 4) == 0.75
