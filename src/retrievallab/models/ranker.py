"""LightGBM re-ranker over ALS and two-tower candidates."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from ..data import Dataset
from ..eval.metrics import mask_train, top_k_items

FEATURES = [
    "als_score",
    "tt_score",
    "als_rank",
    "tt_rank",
    "als_z",
    "tt_z",
    "popularity",
    "mean_rating",
    "genre_match",
    "year",
    "user_activity",
]


class FeatureContext:
    """Pre-computed per-user and per-item features shared by train and serve."""

    def __init__(self, ds: Dataset, als_scores: np.ndarray, tt_scores: np.ndarray, k: int = 100):
        self.ds = ds
        self.als_scores = als_scores
        self.tt_scores = tt_scores
        self.k = k
        self.als_top = top_k_items(mask_train(als_scores, ds.train), k)
        self.tt_top = top_k_items(mask_train(tt_scores, ds.train), k)
        self.pop = np.log1p(ds.item_popularity).astype(np.float32)
        self.mean_rating = ds.item_mean_rating.astype(np.float32)
        self.years = np.where(ds.years > 0, (ds.years - 1990.0) / 20.0, 0.0).astype(np.float32)
        self.counts = np.log1p(np.diff(ds.train.indptr)).astype(np.float32)
        profiles = ds.train @ ds.genres
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.profiles = profiles / norms
        self.genre_norm = np.sqrt(np.maximum(ds.genres.sum(axis=1), 1.0)).astype(np.float32)

    def candidates(self, u: int) -> np.ndarray:
        return np.union1d(self.als_top[u], self.tt_top[u]).astype(np.int64)

    def features(self, u: int, cand: np.ndarray) -> np.ndarray:
        k = self.k
        als_rank = np.full(self.ds.n_items, k + 1, dtype=np.float32)
        als_rank[self.als_top[u]] = np.arange(len(self.als_top[u]), dtype=np.float32)
        tt_rank = np.full(self.ds.n_items, k + 1, dtype=np.float32)
        tt_rank[self.tt_top[u]] = np.arange(len(self.tt_top[u]), dtype=np.float32)

        als_v = self.als_scores[u, cand]
        tt_v = self.tt_scores[u, cand]
        als_z = (als_v - als_v.mean()) / (als_v.std() + 1e-6)
        tt_z = (tt_v - tt_v.mean()) / (tt_v.std() + 1e-6)

        return np.column_stack(
            [
                als_v,
                tt_v,
                als_rank[cand],
                tt_rank[cand],
                als_z,
                tt_z,
                self.pop[cand],
                self.mean_rating[cand],
                (self.profiles[u] @ self.ds.genres[cand].T) / self.genre_norm[cand],
                self.years[cand],
                np.full(len(cand), self.counts[u], dtype=np.float32),
            ]
        ).astype(np.float32)


def build_table(
    ds: Dataset,
    als_scores: np.ndarray,
    tt_scores: np.ndarray,
    label_map: dict[int, int],
    k: int = 100,
    require_positive: bool = False,
) -> dict:
    """One row per (user, candidate) with ranking features and a 0/1 label."""
    ctx = FeatureContext(ds, als_scores, tt_scores, k)
    X_parts, y_parts, groups, user_ids = [], [], [], []
    for u in sorted(label_map):
        cand = ctx.candidates(u)
        x = ctx.features(u, cand)
        y = (cand == label_map[u]).astype(np.int8)
        if require_positive and y.sum() == 0:
            continue
        X_parts.append(x)
        y_parts.append(y)
        groups.append(len(cand))
        user_ids.append(u)

    return {
        "X": np.vstack(X_parts),
        "y": np.concatenate(y_parts),
        "groups": np.asarray(groups, dtype=np.int32),
        "users": np.asarray(user_ids, dtype=np.int64),
    }


def train_ranker(table: dict, cfg: dict, seed: int = 42) -> lgb.LGBMRanker:
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=int(cfg["n_estimators"]),
        learning_rate=float(cfg["learning_rate"]),
        num_leaves=int(cfg["num_leaves"]),
        min_child_samples=int(cfg["min_child_samples"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg["colsample_bytree"]),
        random_state=seed,
        verbosity=-1,
    )
    ranker.fit(table["X"], table["y"], group=table["groups"])
    return ranker


def rank_and_evaluate(
    ranker: lgb.LGBMRanker,
    table: dict,
    k: int = 10,
) -> dict:
    """NDCG@k and Recall@k after re-ranking, plus candidate recall."""
    scores = ranker.predict(table["X"])
    ndcgs, recalls = [], []
    start = 0
    for n in table["groups"]:
        s = scores[start : start + n]
        y = table["y"][start : start + n]
        start += n
        order = np.argsort(-s)[:k]
        hit = y[order].sum() > 0
        ndcgs.append(1.0 / np.log2(np.where(y[order] == 1)[0][0] + 2) if hit else 0.0)
        recalls.append(1.0 if hit else 0.0)

    candidate_hits = float((table["y"] > 0).sum() / len(table["groups"]))
    return {
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"recall@{k}": float(np.mean(recalls)),
        "candidate_recall": candidate_hits,
        "n_users": len(table["groups"]),
    }
