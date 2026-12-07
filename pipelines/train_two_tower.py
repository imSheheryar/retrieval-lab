"""Train the two-tower retrieval model."""
from __future__ import annotations

import time

import numpy as np
import torch

from pipelines.common import artifacts, load, summarize, update_results
from retrievallab.eval.metrics import evaluate_ranking
from retrievallab.models.two_tower import train_two_tower


def main() -> None:
    cfg, ds = load()
    t0 = time.time()
    result = train_two_tower(
        ds,
        dim=int(cfg.two_tower["dim"]),
        hidden=int(cfg.two_tower["hidden"]),
        epochs=int(cfg.two_tower["epochs"]),
        batch_size=int(cfg.two_tower["batch_size"]),
        lr=float(cfg.two_tower["lr"]),
        weight_decay=float(cfg.two_tower["weight_decay"]),
        temperature=float(cfg.two_tower["temperature"]),
        logq=bool(cfg.two_tower["logq"]),
        patience=int(cfg.two_tower["patience"]),
        seed=cfg.seed,
        k=cfg.eval["k"],
    )
    elapsed = time.time() - t0

    k = cfg.eval["k"]
    val_metrics = summarize(
        evaluate_ranking(result["scores"], ds.train, ds.val, k=k, seed=cfg.seed)
    )
    test_metrics = summarize(
        evaluate_ranking(result["scores"], ds.train, ds.test, k=k, seed=cfg.seed)
    )

    out = artifacts(cfg)
    torch.save(
        {
            "state_dict": result["model"].state_dict(),
            "config": dict(cfg.two_tower),
            "n_users": ds.n_users,
            "n_items": ds.n_items,
            "n_genres": int(ds.genres.shape[1]),
        },
        out / "two_tower.pt",
    )
    np.save(out / "two_tower_item_vectors.npy", result["item_vectors"])
    np.save(out / "two_tower_user_vectors.npy", result["user_vectors"])
    np.save(out / "two_tower_scores.npy", result["scores"])

    update_results(
        cfg,
        "two_tower",
        {
            "history": result["history"],
            "best_val_ndcg": result["best_val_ndcg"],
            "val": val_metrics,
            "test": test_metrics,
            "train_seconds": elapsed,
        },
    )
    print(
        f"two-tower: {elapsed:.1f}s | test ndcg@{k} "
        f"{test_metrics[f'ndcg@{k}']:.4f} | val ndcg@{k} {result['best_val_ndcg']:.4f}"
    )


if __name__ == "__main__":
    main()
