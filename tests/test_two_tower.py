from __future__ import annotations

import numpy as np
import torch

from retrievallab.models.two_tower import TwoTower, _log_q, train_two_tower


def test_log_q_normalises_and_floors_zero_popularity():
    pop = np.array([0.0, 1.0, 4.0])
    logq = _log_q(pop)
    assert np.isclose(np.exp(logq).sum(), 1.0)
    assert np.isfinite(logq).all()


def test_forward_shapes():
    model = TwoTower(10, 7, 5, dim=8, hidden=16)
    genres = torch.zeros(7, 5)
    years = torch.zeros(7)
    items = model.item_vectors(genres, years)
    users = model.user_vectors(torch.arange(10), torch.zeros(10, 8))
    assert items.shape == (7, 8)
    assert users.shape == (10, 8)
    assert torch.allclose(items.norm(dim=1), torch.ones(7), atol=1e-5)


def test_training_runs_on_synthetic_data(dataset):
    result = train_two_tower(dataset, dim=8, hidden=16, epochs=1, batch_size=32, verbose=False)
    assert result["scores"].shape == (dataset.n_users, dataset.n_items)
    assert np.isfinite(result["scores"]).all()
    assert len(result["history"]) == 1
