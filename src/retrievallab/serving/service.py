"""Load trained artifacts and serve recommendations."""
from __future__ import annotations

import time

import faiss
import lightgbm as lgb
import numpy as np
import torch

from ..config import load_config
from ..data import get_dataset
from ..models.ranker import FeatureContext
from ..models.two_tower import TwoTower


class RecommenderService:
    def __init__(self, cfg_path: str = "configs/default.yaml"):
        self.cfg = load_config(cfg_path)
        self.ds = get_dataset(
            self.cfg.data["dir"],
            min_rating=self.cfg.data["min_rating"],
            ope_frac=self.cfg.data["ope_frac"],
            min_interactions=self.cfg.data["min_interactions"],
            seed=self.cfg.seed,
        )
        art = self.cfg.path_for("artifacts")
        self.als_scores = np.load(art / "als_scores.npy")
        self.tt_scores = np.load(art / "two_tower_scores.npy")
        self.user_vectors = np.load(art / "two_tower_user_vectors.npy")

        ckpt = torch.load(art / "two_tower.pt", map_location="cpu", weights_only=False)
        self.model = TwoTower(
            ckpt["n_users"],
            ckpt["n_items"],
            ckpt["n_genres"],
            int(ckpt["config"]["dim"]),
            int(ckpt["config"]["hidden"]),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.index = faiss.read_index(str(art / "hnsw.faiss"))
        self.index.hnsw.efSearch = 64
        self.ranker = lgb.Booster(model_file=str(art / "ranker.txt"))
        self.ctx = FeatureContext(
            self.ds, self.als_scores, self.tt_scores, int(self.cfg.eval["retrieval_k"])
        )
        self.request_count = 0
        self.last_latency_ms = 0.0

    def health(self) -> dict:
        return {
            "status": "ok",
            "n_users": self.ds.n_users,
            "n_items": self.ds.n_items,
            "index": "HNSW32",
            "requests": self.request_count,
        }

    def users(self, limit: int = 50) -> list[dict]:
        counts = np.diff(self.ds.train.indptr)
        return [
            {
                "index": int(u),
                "user_id": int(self.ds.user_ids[u]),
                "activity": int(counts[u]),
            }
            for u in range(min(limit, self.ds.n_users))
        ]

    def _describe(self, item_idx: int, score: float) -> dict:
        genres = [
            name
            for name, on in zip(self.ds.genre_names, self.ds.genres[item_idx], strict=True)
            if on > 0
        ]
        return {
            "item_id": int(self.ds.item_ids[item_idx]),
            "title": self.ds.titles[item_idx],
            "genres": genres,
            "year": int(self.ds.years[item_idx]) if self.ds.years[item_idx] > 0 else None,
            "score": float(score),
        }

    def recommend(self, user_idx: int, k: int = 10) -> list[dict]:
        if not 0 <= user_idx < self.ds.n_users:
            raise ValueError(f"user index out of range: {user_idx}")
        t0 = time.perf_counter()
        cand = self.ctx.candidates(user_idx)
        x = self.ctx.features(user_idx, cand)
        scores = self.ranker.predict(x)
        order = np.argsort(-scores)[:k]
        self.request_count += 1
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return [self._describe(int(cand[j]), float(scores[j])) for j in order]

    def retrieve(self, user_idx: int, k: int = 10) -> list[dict]:
        """ANN retrieval only, without the re-ranker (latency demo)."""
        if not 0 <= user_idx < self.ds.n_users:
            raise ValueError(f"user index out of range: {user_idx}")
        t0 = time.perf_counter()
        q = np.ascontiguousarray(self.user_vectors[user_idx : user_idx + 1], dtype=np.float32)
        _, ids = self.index.search(q, k)
        self.request_count += 1
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return [self._describe(int(i), float("nan")) for i in ids[0] if i >= 0]
