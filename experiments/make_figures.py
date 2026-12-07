"""Render the result figures committed to reports/figures."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pipelines.common import reports  # noqa: E402

COLORS = {
    "als": "#4c72b0",
    "tt": "#dd8452",
    "rank": "#55a868",
    "hnsw": "#8172b3",
    "ivf": "#937860",
    "exact": "#333333",
}


def load_results(cfg) -> dict:
    return json.loads((reports(cfg) / "results.json").read_text())


def latency_recall(results: dict, out) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    exact = results["retrieval"]["exact"]
    ax.scatter(exact["p99_ms"], exact["recall@k"], color=COLORS["exact"], marker="*", s=180, label="exact")
    for row in results["retrieval"]["hnsw"]:
        ax.scatter(row["p99_ms"], row["recall@k"], color=COLORS["hnsw"], s=40)
        ax.annotate(f"ef={row['ef_search']}", (row["p99_ms"], row["recall@k"]), fontsize=7, xytext=(4, -8), textcoords="offset points")
    for row in results["retrieval"]["ivfpq"]:
        ax.scatter(row["p99_ms"], row["recall@k"], color=COLORS["ivf"], s=40, marker="s")
        ax.annotate(f"nprobe={row['nprobe']}", (row["p99_ms"], row["recall@k"]), fontsize=7, xytext=(4, -8), textcoords="offset points")
    ax.scatter([], [], color=COLORS["hnsw"], label="HNSW")
    ax.scatter([], [], color=COLORS["ivf"], marker="s", label="IVF-PQ")
    ax.set_xlabel("p99 latency per query (ms)")
    ax.set_ylabel("Recall@100 vs exact")
    ax.set_title("Retrieval frontier: recall vs p99 latency")
    ax.set_ylim(0.3, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "latency_recall.png", dpi=160)
    plt.close(fig)


def ope_bias(results: dict, out) -> None:
    summary = results["ope"]["summary"]
    names = ["naive", "ips", "snips", "dr", "switch"]
    biases = [summary[n]["bias"] for n in names]
    colors = ["#c44e52"] + ["#4c72b0"] * 4
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(names, biases, color=colors, width=0.6)
    ax.axhline(0, color="#333333", linewidth=0.8)
    for bar, name in zip(bars, names, strict=True):
        cov = summary[name]["ci_coverage"]
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + (0.0004 if y >= 0 else -0.0008),
                f"bias {y:+.4f}\nCI cov {cov:.0%}", ha="center", va="bottom" if y >= 0 else "top", fontsize=8)
    ax.set_ylabel("Bias vs simulator ground truth")
    ax.set_title("Off-policy evaluation: naive vs corrected estimators")
    ax.set_ylim(min(biases) - 0.003, max(biases) + 0.004)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ope_bias.png", dpi=160)
    plt.close(fig)


def ablation(cfg, out) -> None:
    path = reports(cfg) / "ablation_two_tower.json"
    rows = json.loads(path.read_text())
    names = [r["name"] for r in rows]
    recall = [r["test_recall@100"] for r in rows]
    coverage = [r["test_coverage"] for r in rows]
    x = np.arange(len(names))
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.bar(x - 0.18, recall, width=0.36, color=COLORS["tt"], label="Recall@100")
    ax1.bar(x + 0.18, coverage, width=0.36, color=COLORS["hnsw"], label="Coverage@100")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("score")
    ax1.set_title("Two-tower ablation: logQ correction and width")
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)


def training(results: dict, out) -> None:
    hist = results["two_tower"]["history"]
    epochs = [h["epoch"] for h in hist]
    loss = [h["loss"] for h in hist]
    ndcg = [h["val_ndcg@10"] for h in hist]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(epochs, loss, color=COLORS["als"], marker="o", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("sampled-softmax loss", color=COLORS["als"])
    ax2 = ax1.twinx()
    ax2.plot(epochs, ndcg, color=COLORS["tt"], marker="s", label="val NDCG@10")
    ax2.set_ylabel("validation NDCG@10", color=COLORS["tt"])
    ax1.set_title("Two-tower training")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=160)
    plt.close(fig)


def main() -> None:
    from retrievallab.config import load_config

    cfg = load_config()
    out = reports(cfg) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    results = load_results(cfg)
    latency_recall(results, out)
    ope_bias(results, out)
    ablation(cfg, out)
    training(results, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
