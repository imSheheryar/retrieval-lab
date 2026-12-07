"""Train the LightGBM re-ranker and compare it with the retrieval baselines."""
from __future__ import annotations

import numpy as np

from pipelines.common import artifacts, load, summarize, update_results
from retrievallab.eval.metrics import evaluate_ranking
from retrievallab.models.ranker import (
    FEATURES,
    build_table,
    rank_and_evaluate,
    train_ranker,
)


def main() -> None:
    cfg, ds = load()
    out = artifacts(cfg)
    als = np.load(out / "als_scores.npy")
    tt = np.load(out / "two_tower_scores.npy")
    k = int(cfg.eval["k"])
    rk = int(cfg.eval["retrieval_k"])

    train_table = build_table(ds, als, tt, ds.val, k=rk, require_positive=True)
    eval_table = build_table(ds, als, tt, ds.test, k=rk)
    print(f"ranker rows: train {len(train_table['y']):,} | eval {len(eval_table['y']):,}")

    ranker = train_ranker(train_table, cfg.ranker, seed=cfg.seed)
    ranker_metrics = rank_and_evaluate(ranker, eval_table, k=k)

    baselines = {
        "als": summarize(evaluate_ranking(als, ds.train, ds.test, k=k, seed=cfg.seed)),
        "two_tower": summarize(evaluate_ranking(tt, ds.train, ds.test, k=k, seed=cfg.seed)),
    }
    retrieval = {
        "als": summarize(evaluate_ranking(als, ds.train, ds.test, k=rk, seed=cfg.seed)),
        "two_tower": summarize(evaluate_ranking(tt, ds.train, ds.test, k=rk, seed=cfg.seed)),
    }

    ranker.booster_.save_model(str(out / "ranker.txt"))
    update_results(
        cfg,
        "ranking",
        {
            "baselines": baselines,
            "retrieval": retrieval,
            "reranker": ranker_metrics,
            "feature_importance": {
                name: float(v)
                for name, v in zip(FEATURES, ranker.feature_importances_, strict=True)
            },
            "n_train_rows": int(len(train_table["y"])),
            "n_eval_rows": int(len(eval_table["y"])),
        },
    )
    print(
        f"reranker ndcg@{k} {ranker_metrics[f'ndcg@{k}']:.4f} | "
        f"candidate recall {ranker_metrics['candidate_recall']:.3f}"
    )


if __name__ == "__main__":
    main()
