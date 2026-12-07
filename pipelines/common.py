"""Shared helpers for pipeline stages."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from retrievallab.config import Config, load_config  # noqa: E402
from retrievallab.data import Dataset, get_dataset  # noqa: E402


def load(cfg_path: str = "configs/default.yaml") -> tuple[Config, Dataset]:
    cfg = load_config(cfg_path)
    ds = get_dataset(
        cfg.data["dir"],
        min_rating=cfg.data["min_rating"],
        ope_frac=cfg.data["ope_frac"],
        min_interactions=cfg.data["min_interactions"],
        seed=cfg.seed,
    )
    return cfg, ds


def artifacts(cfg: Config) -> Path:
    path = cfg.path_for("artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


def reports(cfg: Config) -> Path:
    path = cfg.path_for("reports")
    path.mkdir(parents=True, exist_ok=True)
    return path


def update_results(cfg: Config, section: str, payload: dict) -> None:
    path = reports(cfg) / "results.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = payload
    path.write_text(json.dumps(data, indent=2))


def summarize(metrics: dict) -> dict:
    return {
        k: v
        for k, v in metrics.items()
        if k != "ranked" and not k.startswith("per_user")
    }
