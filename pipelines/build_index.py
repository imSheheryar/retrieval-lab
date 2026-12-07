"""Build FAISS indexes and measure the recall/latency frontier."""
from __future__ import annotations

import numpy as np

from pipelines.common import artifacts, load, update_results
from retrievallab.retrieval.index import (
    benchmark_index,
    build_index,
    save_index,
    set_search_params,
)


def main() -> None:
    cfg, _ = load()
    out = artifacts(cfg)
    item_vectors = np.load(out / "two_tower_item_vectors.npy")
    queries = np.load(out / "two_tower_user_vectors.npy")
    k = int(cfg.eval["retrieval_k"])
    n_q = int(cfg.eval["latency_users"])

    exact = build_index(item_vectors, "exact")
    results = {
        "n_items": int(item_vectors.shape[0]),
        "dim": int(item_vectors.shape[1]),
        "k": k,
        "exact": benchmark_index(
            exact, queries, k=k, n_queries=n_q, seed=cfg.seed, truth_index=exact
        ),
        "hnsw": [],
        "ivfpq": [],
    }

    hnsw = None
    for ef in [16, 32, 64, 128]:
        index = build_index(item_vectors, "hnsw", m=32, ef_construction=200)
        set_search_params(index, ef_search=ef)
        metrics = benchmark_index(
            index, queries, k=k, n_queries=n_q, seed=cfg.seed, truth_index=exact
        )
        results["hnsw"].append({"ef_search": ef, **metrics})
        hnsw = index
        print(f"HNSW ef={ef}: recall {metrics['recall@k']:.3f} p99 {metrics['p99_ms']:.3f} ms")

    ivf = None
    for nprobe in [1, 2, 4, 8, 16]:
        index = build_index(item_vectors, "ivfpq", nlist=32, m=16)
        set_search_params(index, nprobe=nprobe)
        metrics = benchmark_index(
            index, queries, k=k, n_queries=n_q, seed=cfg.seed, truth_index=exact
        )
        results["ivfpq"].append({"nprobe": nprobe, **metrics})
        ivf = index
        print(f"IVF nprobe={nprobe}: recall {metrics['recall@k']:.3f} p99 {metrics['p99_ms']:.3f} ms")

    if hnsw is not None:
        save_index(hnsw, str(out / "hnsw.faiss"))
    if ivf is not None:
        save_index(ivf, str(out / "ivfpq.faiss"))
    update_results(cfg, "retrieval", results)


if __name__ == "__main__":
    main()
