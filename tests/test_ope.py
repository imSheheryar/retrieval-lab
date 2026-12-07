from __future__ import annotations

import numpy as np

from retrievallab.eval.ope import (
    Logs,
    build_policies,
    ground_truth,
    point_estimates,
    simulate_logs,
    softmax_rows,
)


def test_softmax_rows_normalises():
    p = softmax_rows(np.array([[1.0, 2.0, 3.0]]), temperature=1.0)
    assert np.isclose(p.sum(), 1.0)


def test_build_policies_probabilities_sum_to_one():
    als = np.arange(12, dtype=np.float32).reshape(2, 6)
    tt = als[::-1].copy()
    mask = np.zeros((2, 6), dtype=bool)
    rel = np.zeros((2, 6), dtype=np.float32)
    rel[0, 5] = 1
    pol = build_policies(als, tt, mask, rel, candidate_k=4)
    assert pol["p_log"].shape == (2, 4)
    assert np.allclose(pol["p_log"].sum(axis=1), 1.0)
    assert np.allclose(pol["p_target"].sum(axis=1), 1.0)
    assert pol["relevance"].sum() == 1


def test_ground_truth_matches_manual_value():
    pol = {
        "p_target": np.array([[0.9, 0.1]], dtype=np.float64),
        "relevance": np.array([[1.0, 0.0]], dtype=np.float32),
    }
    gt = ground_truth(pol, positions=1)
    assert np.isclose(gt, 0.9)


def test_ips_is_unbiased_on_synthetic_bandit():
    rng = np.random.default_rng(0)
    n = 20000
    # logging policy 0.5/0.5; target policy 0.9/0.1; reward only action 0
    actions = rng.integers(0, 2, size=n)
    propensity = np.full(n, 0.5)
    target_prob = np.where(actions == 0, 0.9, 0.1)
    reward = (actions == 0).astype(float)
    logs = Logs(
        user=np.arange(n),
        item=actions,
        cand=actions,
        pos=np.zeros(n, dtype=int),
        propensity=propensity,
        target_prob=target_prob,
        click=reward,
        exam=np.ones(n),
    )
    r_hat = np.full(n, 0.5)
    model_value = np.full((n, 1), 0.5)
    est = point_estimates(logs, r_hat, model_value)
    assert abs(est["ips"] - 0.9) < 0.02
    assert abs(est["snips"] - 0.9) < 0.02
    assert abs(est["dr"] - 0.9) < 0.02


def test_simulate_logs_respects_position_bias():
    p_log = np.array([[0.5, 0.5]], dtype=np.float64)
    pol = {
        "p_log": p_log,
        "p_target": p_log.copy(),
        "relevance": np.ones((1, 2), dtype=np.float32),
        "candidates": np.array([[0, 1]]),
    }
    logs = simulate_logs(pol, positions=3, rng=np.random.default_rng(1))
    assert len(logs.click) == 3
    assert np.all((logs.click == 0) | (logs.click == 1))
    assert np.allclose(logs.exam, [1.0, 1 / np.log2(3), 0.5])
