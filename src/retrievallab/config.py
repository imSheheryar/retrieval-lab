"""YAML configuration with attribute-style access."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

# Editable installs resolve to the checkout; the Docker image sets
# RETRIEVALLAB_ROOT=/app so data/ and artifacts/ are found after a
# non-editable install into site-packages.
REPO_ROOT = Path(os.environ.get("RETRIEVALLAB_ROOT", Path(__file__).resolve().parents[2]))


class Config:
    def __init__(self, raw: dict, path: Path | None = None):
        self.raw = raw
        self.path = path

    def __getattr__(self, name: str):
        try:
            return self.raw[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc

    def __getitem__(self, name: str):
        return self.raw[name]

    def get(self, name: str, default=None):
        return self.raw.get(name, default)

    def path_for(self, key: str) -> Path:
        """Resolve a path from the ``paths`` section against the repo root."""
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return Config(raw, path)
