"""Run the off-policy evaluation comparison."""
from __future__ import annotations

import numpy as np

from pipelines.common import artifacts, load, update_results
from retrievallab.eval.ope import run_ope


def main() -> None:
    cfg, ds = load()
    out = artifacts(cfg)
    als = np.load(out / "als_scores.npy")
    tt = np.load(out / "two_tower_scores.npy")

    train_dense = ds.train.toarray().astype(bool)
    relevance = np.zeros((ds.n_users, ds.n_items), dtype=np.float32)
    for u, items in ds.ope_relevant.items():
        if items:
            relevance[u, np.fromiter(items, dtype=np.int64)] = 1.0

    result = run_ope(
        als,
        tt,
        train_dense,
        relevance,
        ds.item_popularity,
        n_users=int(cfg.ope["n_users"]),
        positions=int(cfg.ope["positions"]),
        candidate_k=int(cfg.ope["candidate_k"]),
        temperature_log=float(cfg.ope["temperature_log"]),
        temperature_target=float(cfg.ope["temperature_target"]),
        epsilon=float(cfg.ope["epsilon"]),
        seeds=int(cfg.ope["seeds"]),
        bootstrap=int(cfg.ope["bootstrap"]),
        seed=cfg.seed,
    )
    update_results(cfg, "ope", result)
    print(f"OPE ground truth {result['ground_truth']:.4f} | clicks {result['n_clicks_mean']:.1f}")
    for name, row in result["summary"].items():
        print(
            f"{name:6s} bias {row['bias']:+.4f} rmse {row['rmse']:.4f} "
            f"coverage {row['ci_coverage']:.2f}"
        )


if __name__ == "__main__":
    main()
