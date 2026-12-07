"""FAISS indexes (exact, HNSW, IVF-PQ) with recall and latency measurement."""
from __future__ import annotations

import time

import faiss
import numpy as np


def build_index(vectors: np.ndarray, kind: str = "exact", **params) -> faiss.Index:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    dim = vectors.shape[1]
    if kind == "exact":
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, int(params.get("m", 32)))
        index.hnsw.efConstruction = int(params.get("ef_construction", 200))
        index.add(vectors)
    elif kind == "ivfpq":
        nlist = int(params.get("nlist", 64))
        m = int(params.get("m", 8))
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown index kind: {kind}")
    return index


def set_search_params(index: faiss.Index, **params) -> None:
    if isinstance(index, faiss.IndexHNSW) or "HNSW" in type(index).__name__:
        index.hnsw.efSearch = int(params.get("ef_search", 64))
    if hasattr(index, "nprobe"):
        index.nprobe = int(params.get("nprobe", 8))


def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    return index.search(queries, k)


def benchmark_index(
    index: faiss.Index,
    queries: np.ndarray,
    k: int = 100,
    n_queries: int = 1000,
    seed: int = 42,
    truth_index: faiss.Index | None = None,
) -> dict:
    """Recall@k against exact search plus per-query latency percentiles."""
    rng = np.random.default_rng(seed)
    n = min(n_queries, len(queries))
    sample = rng.choice(len(queries), size=n, replace=False)
    q = np.ascontiguousarray(queries[sample], dtype=np.float32)

    if truth_index is None:
        truth_index = index
    _, truth = search(truth_index, q, k)

    latencies = np.empty(n, dtype=np.float64)
    hits = 0
    for j in range(n):
        t0 = time.perf_counter()
        _, ids = search(index, q[j : j + 1], k)
        latencies[j] = (time.perf_counter() - t0) * 1000.0
        hits += len(set(ids[0].tolist()) & set(truth[j].tolist()))

    return {
        "recall@k": hits / (n * k),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "n_queries": n,
    }


def save_index(index: faiss.Index, path: str) -> None:
    faiss.write_index(index, path)


def load_index(path: str) -> faiss.Index:
    return faiss.read_index(path)
