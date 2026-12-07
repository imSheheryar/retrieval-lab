"""Tune and fit the ALS baseline."""
from __future__ import annotations

import time

import numpy as np

from pipelines.common import artifacts, load, summarize, update_results
from retrievallab.eval.metrics import evaluate_ranking
from retrievallab.models.als import tune_als


def main() -> None:
    cfg, ds = load()
    t0 = time.time()
    model, scores, grid = tune_als(
        ds.train,
        ds.val,
        factors_grid=list(cfg.als["factors"]),
        reg_grid=list(cfg.als["regularization"]),
        iterations=int(cfg.als["iterations"]),
        alpha=float(cfg.als["alpha"]),
        seed=cfg.seed,
        k=cfg.eval["k"],
    )
    elapsed = time.time() - t0

    best = max(grid, key=lambda row: row[f"ndcg@{cfg.eval['k']}"])
    k = cfg.eval["k"]
    val_metrics = summarize(evaluate_ranking(scores, ds.train, ds.val, k=k, seed=cfg.seed))
    test_metrics = summarize(evaluate_ranking(scores, ds.train, ds.test, k=k, seed=cfg.seed))

    out = artifacts(cfg)
    np.savez_compressed(
        out / "als_factors.npz",
        user_factors=model.user_factors,
        item_factors=model.item_factors,
        factors=np.array([best["factors"]]),
        regularization=np.array([best["regularization"]]),
    )
    np.save(out / "als_scores.npy", scores)

    update_results(
        cfg,
        "als",
        {
            "best": best,
            "grid": grid,
            "val": val_metrics,
            "test": test_metrics,
            "train_seconds": elapsed,
        },
    )
    print(f"ALS best {best} | test ndcg@{k} {test_metrics[f'ndcg@{k}']:.4f}")


if __name__ == "__main__":
    main()
