"""ALS baseline built on the implicit library, with a small validation grid."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

from ..eval.metrics import evaluate_ranking


def fit_als(
    train: sp.csr_matrix,
    factors: int = 64,
    regularization: float = 0.05,
    iterations: int = 12,
    alpha: float = 1.0,
    seed: int = 42,
) -> AlternatingLeastSquares:
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        alpha=alpha,
        random_state=seed,
        use_gpu=False,
    )
    model.fit(train, show_progress=False)
    return model


def als_scores(model: AlternatingLeastSquares) -> np.ndarray:
    return (model.user_factors @ model.item_factors.T).astype(np.float32)


def tune_als(
    train: sp.csr_matrix,
    val: dict[int, int],
    factors_grid: list[int],
    reg_grid: list[float],
    iterations: int = 12,
    alpha: float = 1.0,
    seed: int = 42,
    k: int = 10,
) -> tuple[AlternatingLeastSquares, np.ndarray, list[dict]]:
    """Grid-search factors and regularization on validation NDCG@k."""
    results: list[dict] = []
    best_model = None
    best_score = -1.0
    best_scores = None
    for factors in factors_grid:
        for reg in reg_grid:
            model = fit_als(train, factors, reg, iterations, alpha, seed)
            scores = als_scores(model)
            metrics = evaluate_ranking(scores, train, val, k=k, n_boot=100, seed=seed)
            entry = {
                "factors": factors,
                "regularization": reg,
                f"ndcg@{k}": metrics[f"ndcg@{k}"],
                f"recall@{k}": metrics[f"recall@{k}"],
                "coverage": metrics["coverage"],
            }
            results.append(entry)
            if metrics[f"ndcg@{k}"] > best_score:
                best_score = metrics[f"ndcg@{k}"]
                best_model = model
                best_scores = scores
    assert best_model is not None and best_scores is not None
    return best_model, best_scores, results
