from __future__ import annotations

import numpy as np

from retrievallab.retrieval.index import benchmark_index, build_index, search


def _vectors(n=500, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def test_exact_index_matches_numpy():
    items = _vectors()
    q = items[:10]
    index = build_index(items, "exact")
    _, ids = search(index, q, 5)
    expected = np.argsort(-(q @ items.T), axis=1)[:, :5]
    assert np.array_equal(ids, expected)


def test_hnsw_recall_is_high():
    items = _vectors()
    q = items[:200]
    exact = build_index(items, "exact")
    hnsw = build_index(items, "hnsw", m=32)
    hnsw.hnsw.efSearch = 128
    result = benchmark_index(hnsw, q, k=10, n_queries=100, truth_index=exact)
    assert result["recall@k"] > 0.9
