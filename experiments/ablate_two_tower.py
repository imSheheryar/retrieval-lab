"""Small ablation: logQ correction and model width."""
from __future__ import annotations

import json

from pipelines.common import load, reports
from retrievallab.eval.metrics import evaluate_ranking
from retrievallab.models.two_tower import train_two_tower

VARIANTS = [
    {"name": "base", "dim": 64, "hidden": 128, "lr": 1e-3, "epochs": 8, "patience": 2, "logq": True},
    {"name": "no_logq", "dim": 64, "hidden": 128, "lr": 1e-3, "epochs": 8, "patience": 2, "logq": False},
    {"name": "wide", "dim": 128, "hidden": 256, "lr": 2e-3, "epochs": 10, "patience": 3, "logq": True},
]


def main() -> None:
    cfg, ds = load()
    out = []
    for v in VARIANTS:
        result = train_two_tower(
            ds,
            dim=v["dim"],
            hidden=v["hidden"],
            lr=v["lr"],
            epochs=v["epochs"],
            patience=v["patience"],
            logq=v["logq"],
            seed=cfg.seed,
            k=10,
            verbose=False,
        )
        val = evaluate_ranking(result["scores"], ds.train, ds.val, k=10, n_boot=100, seed=cfg.seed)
        test100 = evaluate_ranking(
            result["scores"], ds.train, ds.test, k=100, n_boot=100, seed=cfg.seed
        )
        row = {
            "name": v["name"],
            "dim": v["dim"],
            "hidden": v["hidden"],
            "logq": v["logq"],
            "val_ndcg@10": val["ndcg@10"],
            "test_recall@100": test100["recall@100"],
            "test_coverage": test100["coverage"],
            "epochs_run": len(result["history"]),
        }
        out.append(row)
        print(json.dumps(row))
    (reports(cfg) / "ablation_two_tower.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
