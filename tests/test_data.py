from __future__ import annotations

import numpy as np

from retrievallab.data import load_dataset, save_dataset


def test_split_has_no_leakage(dataset):
    for u in range(dataset.n_users):
        train_items = set(dataset.train[u].indices.tolist())
        assert dataset.val[u] not in train_items
        assert dataset.test[u] not in train_items
        assert not (dataset.ope_relevant[u] & train_items)


def test_save_load_round_trip(dataset, tmp_path):
    path = tmp_path / "ds.npz"
    save_dataset(dataset, path)
    loaded = load_dataset(path)
    assert loaded.n_users == dataset.n_users
    assert loaded.n_items == dataset.n_items
    assert loaded.train.nnz == dataset.train.nnz
    assert loaded.val == dataset.val
    assert loaded.test == dataset.test
    assert loaded.ope_relevant == dataset.ope_relevant
    assert np.allclose(loaded.genres, dataset.genres)
    assert loaded.titles == dataset.titles
