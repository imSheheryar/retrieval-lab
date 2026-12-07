"""Two-tower retrieval model with in-batch negatives and logQ correction.

User tower: user embedding + mean of the user's training item embeddings.
Item tower: item embedding + genres + release year.
Training: sampled softmax over in-batch negatives, with the logQ correction
from the sampled-softmax literature to compensate for popularity bias.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import Dataset
from ..eval.metrics import evaluate_ranking


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_genres: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.ReLU(), nn.Linear(hidden, dim)
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(dim + n_genres + 1, hidden), nn.ReLU(), nn.Linear(hidden, dim)
        )
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        for mlp in (self.user_mlp, self.item_mlp):
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def user_vectors(self, user_idx: torch.Tensor, hist_mean: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_emb(user_idx), hist_mean], dim=1)
        return F.normalize(self.user_mlp(x), dim=1)

    def item_vectors(self, genres: torch.Tensor, years: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_emb.weight, genres, years[:, None]], dim=1)
        return F.normalize(self.item_mlp(x), dim=1)

    def item_vectors_for(
        self, item_idx: torch.Tensor, genres: torch.Tensor, years: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat(
            [self.item_emb(item_idx), genres[item_idx], years[item_idx, None]], dim=1
        )
        return F.normalize(self.item_mlp(x), dim=1)


def _log_q(item_popularity: np.ndarray) -> np.ndarray:
    q = np.power(item_popularity.astype(np.float64), 0.75)
    positive = q > 0
    if positive.any():
        q[~positive] = q[positive].min()
    q = q / q.sum()
    return np.log(np.maximum(q, 1e-12)).astype(np.float32)


def train_two_tower(
    ds: Dataset,
    dim: int = 64,
    hidden: int = 128,
    epochs: int = 8,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    temperature: float = 20.0,
    logq: bool = True,
    patience: int = 2,
    seed: int = 42,
    k: int = 10,
    verbose: bool = True,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(6, torch.get_num_threads())))

    model = TwoTower(ds.n_users, ds.n_items, ds.genres.shape[1], dim, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    genres_t = torch.as_tensor(ds.genres, dtype=torch.float32)
    years_norm = np.where(ds.years > 0, (ds.years - 1990.0) / 20.0, 0.0).astype(np.float32)
    years_t = torch.as_tensor(years_norm, dtype=torch.float32)
    logq_t = torch.as_tensor(_log_q(ds.item_popularity))[None, :]

    history = ds.train.tocsr()
    counts = np.diff(history.indptr).astype(np.float32)
    counts_t = torch.as_tensor(counts)[:, None].clamp(min=1.0)

    pairs = np.stack(history.nonzero(), axis=1).astype(np.int64)
    n_pairs = len(pairs)
    if verbose:
        print(f"two-tower: {n_pairs:,} training pairs, {ds.n_users} users, {ds.n_items} items")

    best_ndcg = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history_log: list[dict] = []
    stale = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        hist_sum = history @ model.item_emb.weight.detach().numpy()
        hist_sum_t = torch.as_tensor(hist_sum, dtype=torch.float32)
        perm = np.random.permutation(n_pairs)
        epoch_loss = 0.0
        n_batches = 0

        model.train()
        for start in range(0, n_pairs, batch_size):
            idx = perm[start : start + batch_size]
            u = torch.as_tensor(pairs[idx, 0], dtype=torch.long)
            i = torch.as_tensor(pairs[idx, 1], dtype=torch.long)

            pooled = (hist_sum_t[u] - model.item_emb.weight[i].detach()) / counts_t[u]
            user_vec = model.user_vectors(u, pooled)
            item_vec = model.item_vectors_for(i, genres_t, years_t)

            logits = user_vec @ item_vec.T * temperature
            if logq:
                logits = logits - logq_t[:, i]
            same = i[:, None] == i[None, :]
            eye = torch.eye(len(i), dtype=torch.bool)
            logits = logits.masked_fill(same & ~eye, -1e9)

            loss = F.cross_entropy(logits, torch.arange(len(i)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            # Recompute the user history mean with the *current* item embeddings.
            # Using the epoch-start copy would make the early-stopping score
            # inconsistent with the restored best model.
            hist_sum = history @ model.item_emb.weight.detach().numpy()
            hist_sum_t = torch.as_tensor(hist_sum, dtype=torch.float32)
            hist_mean = hist_sum_t / counts_t
            users = torch.arange(ds.n_users)
            user_vec = model.user_vectors(users, hist_mean)
            item_vec = model.item_vectors(genres_t, years_t)
            scores = (user_vec @ item_vec.T).numpy().astype(np.float32)

        metrics = evaluate_ranking(scores, ds.train, ds.val, k=k, n_boot=100, seed=seed)
        entry = {
            "epoch": epoch,
            "loss": epoch_loss / max(n_batches, 1),
            f"val_ndcg@{k}": metrics[f"ndcg@{k}"],
            f"val_recall@{k}": metrics[f"recall@{k}"],
            "val_coverage": metrics["coverage"],
            "elapsed_s": time.time() - t0,
        }
        history_log.append(entry)
        if verbose:
            print(
                f"epoch {epoch}: loss {entry['loss']:.4f} | "
                f"val ndcg@{k} {entry[f'val_ndcg@{k}']:.4f} | "
                f"coverage {entry['val_coverage']:.3f}"
            )

        if metrics[f"ndcg@{k}"] > best_ndcg + 1e-6:
            best_ndcg = metrics[f"ndcg@{k}"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        hist_sum = history @ model.item_emb.weight.detach().numpy()
        hist_sum_t = torch.as_tensor(hist_sum, dtype=torch.float32)
        hist_mean = hist_sum_t / counts_t
        users = torch.arange(ds.n_users)
        user_vec = model.user_vectors(users, hist_mean).numpy().astype(np.float32)
        item_vec = model.item_vectors(genres_t, years_t).numpy().astype(np.float32)
    scores = user_vec @ item_vec.T

    return {
        "model": model,
        "scores": scores.astype(np.float32),
        "user_vectors": user_vec,
        "item_vectors": item_vec,
        "history": history_log,
        "best_val_ndcg": best_ndcg,
    }
