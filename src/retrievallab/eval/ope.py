"""Off-policy evaluation for top-k recommenders.

The simulator defines a logging policy (softmax over ALS scores), samples
impressions with position bias, and generates clicks from a held-out
relevance set.  Naive, IPS, SNIPS, DR and SWITCH estimators are compared
against the exact policy value of the target policy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Logs:
    user: np.ndarray
    item: np.ndarray
    cand: np.ndarray
    pos: np.ndarray
    propensity: np.ndarray
    target_prob: np.ndarray
    click: np.ndarray
    exam: np.ndarray


def softmax_rows(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(scores, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def build_policies(
    als_scores: np.ndarray,
    tt_scores: np.ndarray,
    train_mask: np.ndarray,
    relevance: np.ndarray,
    candidate_k: int = 200,
    temperature_log: float = 0.5,
    temperature_target: float = 0.7,
    epsilon: float = 0.01,
) -> dict:
    """Per-user candidate sets and epsilon-smoothed logging/target policies.

    ``train_mask`` is a boolean matrix where True means the item is in the
    user's training history and must not be recommended.
    """
    n_users, n_items = als_scores.shape
    k = min(candidate_k, n_items)
    masked = np.where(train_mask, -np.inf, als_scores)
    candidates = np.argpartition(-masked, k - 1, axis=1)[:, :k]
    rows = np.arange(n_users)[:, None]
    # order candidates by ALS score for readability
    order = np.argsort(-masked[rows, candidates], axis=1)
    candidates = candidates[rows, order]

    als_c = als_scores[rows, candidates]
    tt_c = tt_scores[rows, candidates]
    p_log = (1.0 - epsilon) * softmax_rows(als_c, temperature_log) + epsilon / k
    p_target = (1.0 - epsilon) * softmax_rows(tt_c, temperature_target) + epsilon / k
    rel_c = relevance[rows, candidates].astype(np.float32)

    return {
        "candidates": candidates,
        "p_log": p_log,
        "p_target": p_target,
        "relevance": rel_c,
    }


def simulate_logs(policies: dict, positions: int, rng: np.random.Generator) -> Logs:
    """Sample one slate per user; clicks follow examination x relevance."""
    p_log = policies["p_log"]
    p_target = policies["p_target"]
    rel = policies["relevance"]
    candidates = policies["candidates"]
    n_users, k = p_log.shape

    exam_levels = 1.0 / np.log2(np.arange(2, positions + 2))
    users, items, cands, poss, props, tprops, clicks = [], [], [], [], [], [], []
    for u in range(n_users):
        draw = rng.choice(k, size=positions, replace=True, p=p_log[u])
        for pos, c in enumerate(draw):
            exam = exam_levels[pos]
            click = float(rng.random() < exam * rel[u, c])
            users.append(u)
            cands.append(int(c))
            items.append(int(candidates[u, c]))
            poss.append(pos)
            props.append(float(p_log[u, c]))
            tprops.append(float(p_target[u, c]))
            clicks.append(click)

    return Logs(
        user=np.asarray(users, dtype=np.int64),
        item=np.asarray(items, dtype=np.int64),
        cand=np.asarray(cands, dtype=np.int64),
        pos=np.asarray(poss, dtype=np.int64),
        propensity=np.asarray(props, dtype=np.float64),
        target_prob=np.asarray(tprops, dtype=np.float64),
        click=np.asarray(clicks, dtype=np.float64),
        exam=exam_levels[np.asarray(poss, dtype=np.int64)],
    )


def ground_truth(policies: dict, positions: int) -> float:
    """Exact average reward per impression for the target policy."""
    exam_mean = (1.0 / np.log2(np.arange(2, positions + 2))).mean()
    per_user = (policies["p_target"] * policies["relevance"]).sum(axis=1)
    return float(exam_mean * per_user.mean())


def fit_reward_model(
    logs: Logs,
    n_users: int,
    n_items: int,
    item_popularity: np.ndarray,
    n_positions: int,
    dim: int = 16,
    epochs: int = 60,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> dict:
    """Matrix-factorisation click model with position and popularity biases."""
    torch.manual_seed(seed)
    pop = np.log1p(item_popularity).astype(np.float32)
    pop = pop / max(pop.max(), 1.0)

    U = torch.nn.Parameter(torch.randn(n_users, dim) * 0.1)
    V = torch.nn.Parameter(torch.randn(n_items, dim) * 0.1)
    b_pos = torch.nn.Parameter(torch.zeros(n_positions))
    w_pop = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([U, V, b_pos, w_pop], lr=lr, weight_decay=weight_decay)

    user = torch.as_tensor(logs.user, dtype=torch.long)
    item = torch.as_tensor(logs.item, dtype=torch.long)
    pos = torch.as_tensor(logs.pos, dtype=torch.long)
    click = torch.as_tensor(logs.click, dtype=torch.float32)
    pop_t = torch.as_tensor(pop)

    for _ in range(epochs):
        logits = (U[user] * V[item]).sum(1) + b_pos[pos] + w_pop * pop_t[item]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, click)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return {
        "U": U.detach().numpy(),
        "V": V.detach().numpy(),
        "b_pos": b_pos.detach().numpy(),
        "w_pop": float(w_pop.detach().numpy()[0]),
        "pop": pop,
        "final_loss": float(loss.item()),
    }


def reward_predictions(
    model: dict,
    logs: Logs,
    policies: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row r_hat and per-row model value sum_i pi(i) r_hat(i)."""
    U, V, b_pos, w_pop, pop = (
        model["U"], model["V"], model["b_pos"], model["w_pop"], model["pop"],
    )
    n_users, k = policies["p_target"].shape
    positions = len(b_pos)
    candidates = policies["candidates"]
    p_target = policies["p_target"]

    # r_hat for the logged rows
    r_hat = 1.0 / (
        1.0
        + np.exp(
            -(
                (U[logs.user] * V[logs.item]).sum(1)
                + b_pos[logs.pos]
                + w_pop * pop[logs.item]
            )
        )
    )

    # model value per (user, position)
    model_value = np.zeros((n_users, positions), dtype=np.float64)
    for u in range(n_users):
        cand = candidates[u]
        logits = U[u] @ V[cand].T + b_pos[:, None] + w_pop * pop[cand][None, :]
        model_value[u] = (1.0 / (1.0 + np.exp(-logits))) @ p_target[u]

    return r_hat, model_value


def point_estimates(logs: Logs, r_hat: np.ndarray, model_value: np.ndarray) -> dict:
    w = logs.target_prob / logs.propensity
    return {
        "naive": float(logs.click.mean()),
        "ips": float((w * logs.click).mean()),
        "snips": float((w * logs.click).sum() / w.sum()),
        "dr": float((w * (logs.click - r_hat) + model_value[logs.user, logs.pos]).mean()),
    }


def cluster_bootstrap(
    stat_fn,
    user_ids: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    row_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Resample users (clusters), not rows, to respect within-user correlation."""
    if row_idx is None:
        unique = np.unique(user_ids)
        rows_by_user = [np.where(user_ids == u)[0] for u in unique]
        max_rows = max(len(r) for r in rows_by_user)
        row_idx = np.full((len(unique), max_rows), -1, dtype=np.int64)
        for j, rows in enumerate(rows_by_user):
            row_idx[j, : len(rows)] = rows
    n_users = row_idx.shape[0]

    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_users, size=n_users)
        rows = row_idx[pick].ravel()
        out[b] = stat_fn(rows[rows >= 0])
    return out


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _stats_fns(logs: Logs, w: np.ndarray, r_hat: np.ndarray, model_value: np.ndarray) -> dict:
    """Closures over one simulation seed, returned as plain functions."""

    def naive(rows: np.ndarray) -> float:
        return float(logs.click[rows].mean())

    def ips(rows: np.ndarray) -> float:
        return float((w[rows] * logs.click[rows]).mean())

    def snips(rows: np.ndarray) -> float:
        return float((w[rows] * logs.click[rows]).sum() / w[rows].sum())

    def dr(rows: np.ndarray) -> float:
        return float(
            (
                w[rows] * (logs.click[rows] - r_hat[rows])
                + model_value[logs.user[rows], logs.pos[rows]]
            ).mean()
        )

    return {"naive": naive, "ips": ips, "snips": snips, "dr": dr}


def run_ope(
    als_scores: np.ndarray,
    tt_scores: np.ndarray,
    train: np.ndarray,
    ope_relevant: np.ndarray,
    item_popularity: np.ndarray,
    n_users: int = 3000,
    positions: int = 8,
    candidate_k: int = 200,
    temperature_log: float = 0.5,
    temperature_target: float = 0.7,
    epsilon: float = 0.01,
    seeds: int = 20,
    bootstrap: int = 500,
    seed: int = 42,
) -> dict:
    """Run the full OPE comparison over several simulation seeds."""
    rng = np.random.default_rng(seed)
    eligible = np.where(ope_relevant.sum(axis=1) > 0)[0]
    n_sel = min(n_users, len(eligible))
    selected = np.sort(rng.choice(eligible, size=n_sel, replace=False))

    train_mask = train[selected].astype(bool)
    policies = build_policies(
        als_scores[selected],
        tt_scores[selected],
        train_mask,
        ope_relevant[selected],
        candidate_k=candidate_k,
        temperature_log=temperature_log,
        temperature_target=temperature_target,
        epsilon=epsilon,
    )
    gt = ground_truth(policies, positions)
    row_idx = np.arange(n_sel * positions, dtype=np.int64).reshape(n_sel, positions)

    per_seed = []
    for s in range(seeds):
        sim_rng = np.random.default_rng(seed + 1000 + s)
        logs = simulate_logs(policies, positions, sim_rng)
        model = fit_reward_model(
            logs, n_sel, als_scores.shape[1], item_popularity, positions,
            seed=seed + s,
        )
        r_hat, model_value = reward_predictions(model, logs, policies)
        points = point_estimates(logs, r_hat, model_value)

        w = logs.target_prob / logs.propensity
        stats = _stats_fns(logs, w, r_hat, model_value)
        cis = {}
        for name, fn in stats.items():
            boot = cluster_bootstrap(fn, logs.user, bootstrap, sim_rng, row_idx=row_idx)
            cis[name] = bootstrap_ci(boot)

        # SWITCH: pick the estimator with the lower bootstrap variance
        var_ips = float(
            np.var(cluster_bootstrap(stats["ips"], logs.user, 200, sim_rng, row_idx=row_idx))
        )
        var_dr = float(
            np.var(cluster_bootstrap(stats["dr"], logs.user, 200, sim_rng, row_idx=row_idx))
        )
        chosen = "ips" if var_ips <= var_dr else "dr"
        points["switch"] = points[chosen]
        cis["switch"] = cis[chosen]

        per_seed.append(
            {
                "seed": s,
                "n_clicks": int(logs.click.sum()),
                "estimates": points,
                "ci": cis,
                "switch_choice": chosen,
                "reward_model_loss": model["final_loss"],
            }
        )

    summary = {}
    for name in ["naive", "ips", "snips", "dr", "switch"]:
        values = np.array([row["estimates"][name] for row in per_seed])
        covered = np.mean(
            [
                row["ci"][name][0] <= gt <= row["ci"][name][1]
                for row in per_seed
            ]
        )
        summary[name] = {
            "mean_estimate": float(values.mean()),
            "bias": float(values.mean() - gt),
            "rmse": float(np.sqrt(np.mean((values - gt) ** 2))),
            "ci_coverage": float(covered),
            "ci_width": float(
                np.mean([row["ci"][name][1] - row["ci"][name][0] for row in per_seed])
            ),
        }

    return {
        "ground_truth": gt,
        "n_users": int(n_sel),
        "positions": positions,
        "candidate_k": candidate_k,
        "n_clicks_mean": float(np.mean([row["n_clicks"] for row in per_seed])),
        "summary": summary,
        "per_seed": per_seed,
    }
