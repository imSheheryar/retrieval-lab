"""Synthetic fixtures so the test suite never downloads data."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from retrievallab.data import Dataset


def make_dataset(n_users: int = 60, n_items: int = 30, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    train = sp.random(n_users, n_items, density=0.2, format="csr", random_state=seed)
    train.data[:] = 1.0
    # make sure every user has at least one interaction
    for u in range(n_users):
        if train.indptr[u] == train.indptr[u + 1]:
            train[u, int(rng.integers(0, n_items))] = 1.0
    train.sort_indices()

    val, test, ope = {}, {}, {}
    for u in range(n_users):
        seen = set(train[u].indices.tolist())
        pool = [i for i in range(n_items) if i not in seen]
        rng.shuffle(pool)
        val[u] = pool[0]
        test[u] = pool[1]
        ope[u] = {pool[2]}
    genres = rng.integers(0, 2, size=(n_items, 5)).astype(np.float32)
    years = rng.integers(1950, 2000, size=n_items).astype(np.float32)
    return Dataset(
        train=train,
        val=val,
        test=test,
        ope_relevant=ope,
        n_users=n_users,
        n_items=n_items,
        user_ids=np.arange(n_users) + 1,
        item_ids=np.arange(n_items) + 100,
        titles=[f"Movie {i}" for i in range(n_items)],
        genres=genres,
        genre_names=["A", "B", "C", "D", "E"],
        years=years,
        item_mean_rating=rng.uniform(1, 5, size=n_items).astype(np.float32),
        item_popularity=np.asarray(train.sum(axis=0)).ravel().astype(np.float32),
    )


@pytest.fixture
def dataset() -> Dataset:
    return make_dataset()
