"""Ranking metrics used by every stage of the pipeline."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import scipy.sparse as sp


def mask_train(scores: np.ndarray, train: sp.csr_matrix) -> np.ndarray:
    """Set training interactions to -inf so they can never be recommended."""
    out = np.array(scores, dtype=np.float32, copy=True)
    rows = np.repeat(np.arange(train.shape[0]), np.diff(train.indptr))
    out[rows, train.indices] = -np.inf
    return out


def top_k_items(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k items per row, sorted by descending score."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def _as_set(relevant: dict[int, int | Iterable[int]]) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for u, items in relevant.items():
        if isinstance(items, (set, list, tuple, np.ndarray)):
            out[u] = set(int(i) for i in items)
        else:
            out[u] = {int(items)}
    return out


def ndcg_at_k(
    ranked: np.ndarray,
    relevant: dict[int, int | Iterable[int]],
    k: int,
) -> dict[int, float]:
    rel = _as_set(relevant)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    out: dict[int, float] = {}
    for u, items in rel.items():
        if not items:
            continue
        hits = np.fromiter((1.0 if i in items else 0.0 for i in ranked[u]), float, k)
        dcg = float((hits * discounts).sum())
        idcg = float(discounts[: min(len(items), k)].sum())
        out[u] = dcg / idcg if idcg > 0 else 0.0
    return out


def recall_at_k(
    ranked: np.ndarray,
    relevant: dict[int, int | Iterable[int]],
    k: int,
) -> dict[int, float]:
    rel = _as_set(relevant)
    out: dict[int, float] = {}
    for u, items in rel.items():
        if not items:
            continue
        hits = sum(1 for i in ranked[u][:k] if i in items)
        out[u] = hits / min(len(items), k)
    return out


def coverage_at_k(ranked: np.ndarray, n_items: int) -> float:
    """Fraction of the catalogue that appears in at least one user's top-k."""
    return float(len(np.unique(ranked)) / n_items)


def bootstrap_ci(
    values: dict[int, float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and 95% percentile interval over users."""
    arr = np.asarray(list(values.values()) if isinstance(values, dict) else values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def evaluate_ranking(
    scores: np.ndarray,
    train: sp.csr_matrix,
    relevant: dict[int, int | Iterable[int]],
    k: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """NDCG@k, Recall@k and catalogue coverage for a dense score matrix."""
    ranked = top_k_items(mask_train(scores, train), k)
    ndcg = ndcg_at_k(ranked, relevant, k)
    recall = recall_at_k(ranked, relevant, k)
    ndcg_mean, ndcg_lo, ndcg_hi = bootstrap_ci(ndcg, n_boot=n_boot, seed=seed)
    recall_mean, recall_lo, recall_hi = bootstrap_ci(recall, n_boot=n_boot, seed=seed)
    return {
        f"ndcg@{k}": ndcg_mean,
        f"ndcg@{k}_ci": [ndcg_lo, ndcg_hi],
        f"recall@{k}": recall_mean,
        f"recall@{k}_ci": [recall_lo, recall_hi],
        "coverage": coverage_at_k(ranked, scores.shape[1]),
        "n_users": len(ndcg),
        "per_user_ndcg": ndcg,
        "per_user_recall": recall,
        "ranked": ranked,
    }


def candidate_recall(
    ranked: np.ndarray,
    relevant: dict[int, int | Iterable[int]],
) -> float:
    """Fraction of users whose relevant item appears anywhere in the candidate list."""
    rel = _as_set(relevant)
    hits = sum(1 for u, items in rel.items() if items & set(ranked[u].tolist()))
    return hits / max(len(rel), 1)
