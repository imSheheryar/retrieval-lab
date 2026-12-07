"""Download MovieLens-1M and build the temporal splits."""
from __future__ import annotations

import json

from pipelines.common import reports, update_results
from retrievallab.config import load_config
from retrievallab.data import prepare_dataset, processed_path, save_dataset


def main() -> None:
    cfg = load_config()
    ds = prepare_dataset(
        cfg.data["dir"],
        min_rating=cfg.data["min_rating"],
        ope_frac=cfg.data["ope_frac"],
        min_interactions=cfg.data["min_interactions"],
        seed=cfg.seed,
    )
    save_dataset(ds, processed_path(cfg.data["dir"]))
    update_results(cfg, "dataset", ds.stats)
    (reports(cfg) / "dataset.json").write_text(json.dumps(ds.stats, indent=2))
    print(json.dumps(ds.stats, indent=2))


if __name__ == "__main__":
    main()
