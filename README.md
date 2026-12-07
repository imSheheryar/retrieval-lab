# retrieval-lab

[![CI](https://github.com/imSheheryar/retrieval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/imSheheryar/retrieval-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Two-tower retrieval → LightGBM ranking → off-policy evaluation, on MovieLens-1M.** A reproducible pipeline that measures not only how good the recommendations are, but whether the offline evaluation can be trusted at all.

## The headline: my offline evaluation was over-optimistic by 18%

The usual recommender demo reports NDCG on a held-out split and stops there. But a model metric is not a policy metric: when you evaluate a new ranking policy on logged interactions, the logged data was produced by a *different* policy, with position bias on top.

I simulated a position-biased logging policy (8 slots, 200 candidates per query, ~890 clicks per run, 20 runs) where the true value of the target policy is known by construction: **0.0315**.

| Estimator | Estimate | Bias | RMSE | 95% CI coverage |
|---|---|---|---|---|
| Naive replay | 0.0371 | **+0.0056 (+17.8%)** | 0.0057 | 0% |
| IPS | 0.0317 | +0.0002 | 0.0011 | 95% |
| SNIPS | 0.0316 | +0.0002 | 0.0011 | 95% |
| Doubly robust | 0.0311 | −0.0003 | 0.0010 | 100% |
| SWITCH | 0.0314 | −0.0001 | 0.0011 | 100% |

![Off-policy evaluation bias](reports/figures/ope_bias.png)

The naive estimator would have told me the policy was 18% better than it is, with a confidence interval that never covers the truth. Propensity weighting fixes the point estimate; the doubly robust estimator also fixes the uncertainty.

## What's in the pipeline

- **Retrieval** — a two-tower model in PyTorch (in-batch negatives, sampled-softmax with logQ popularity correction) and a tuned implicit-feedback ALS baseline, both served through FAISS (HNSW and IVF-PQ), benchmarked against exact search.
- **Ranking** — LightGBM LambdaRank over 11 features from both retrievers plus item metadata and user activity, on the union of the two retrievers' top-100 candidates.
- **Evaluation** — per-user temporal leave-one-out split, NDCG@k / Recall@k with cluster-bootstrap confidence intervals, catalogue coverage, ANN recall/latency frontiers, and IPS/SNIPS/DR/SWITCH off-policy estimators.
- **Serving** — FastAPI with a small demo page, a Dockerfile and docker-compose, 18 tests and GitHub Actions CI.

```mermaid
flowchart LR
    A["MovieLens-1M<br/>ratings ≥ 4"] --> B["Per-user temporal split"]
    B --> C["Train<br/>448,179 interactions"]
    B --> V["Validation<br/>2nd-last item"]
    B --> T["Test<br/>last item"]
    B --> O["OPE holdout<br/>20% of the rest"]
    C --> D1["ALS baseline<br/>32 factors"]
    C --> D2["Two-tower<br/>128d, logQ"]
    D2 --> E["FAISS HNSW / IVF-PQ"]
    D1 --> F["Candidate union<br/>top-100 each"]
    E --> F
    F --> G["LightGBM LambdaRank<br/>11 features"]
    G --> H["Top-10 ranking"]
    O --> I["Position-biased<br/>logging simulator"]
    I --> J["IPS / SNIPS / DR / SWITCH"]
```

## Results

Dataset after filtering: **6,034 users, 3,533 items, 575,272 interactions** (density 0.021). Every user contributes one validation and one test interaction, so NDCG@10 is computed over 6,034 queries; brackets are 95% cluster-bootstrap intervals over users.

### Ranking quality (test)

| Model | NDCG@10 | Recall@10 | Coverage@10 |
|---|---|---|---|
| ALS (tuned: 32 factors, λ=0.1) | 0.0261 [0.0232, 0.0291] | 0.0563 | 0.147 |
| Two-tower (128d, logQ) | 0.0279 [0.0248, 0.0311] | 0.0583 | 0.620 |
| **Two-tower + LightGBM re-ranker** | **0.0338** | **0.0724** | — |

The re-ranker lifts NDCG@10 by **+29% over ALS** and **+21% over the two-tower alone**. Its ceiling is candidate recall: the union of both retrievers retrieves the relevant item for 44.8% of users at k=100, and the ranker's recall@10 of 0.0724 is measured against all users, not only the ones with a retrieved candidate.

### Candidate generation (test, k=100)

| Retriever | Recall@100 | NDCG@100 | Coverage@100 |
|---|---|---|---|
| ALS | 0.3293 [0.3172, 0.3407] | 0.0782 | 0.363 |
| Two-tower | 0.3565 [0.3442, 0.3678] | 0.0845 | 0.900 |
| Union (re-ranker input) | 0.4480 | — | — |

The two-tower reaches 90% of the catalogue at k=100 versus 36% for ALS, which is the point of learned retrieval: better recall without collapsing onto head items.

### ANN vs exact search (1,000 queries, k=100)

| Index | Setting | Recall@100 | p50 (ms) | p99 (ms) |
|---|---|---|---|---|
| Exact (flat) | — | 1.000 | 0.120 | 0.151 |
| HNSW32 | efSearch=16 | 0.700 | 0.048 | 0.073 |
| HNSW32 | efSearch=32 | 0.868 | 0.065 | 0.089 |
| HNSW32 | efSearch=64 | 0.971 | 0.090 | 0.178 |
| HNSW32 | efSearch=128 | 0.997 | 0.142 | 0.177 |
| IVF-PQ (32 lists, 16 subquantizers) | nprobe=1 | 0.405 | 0.052 | 0.067 |
| IVF-PQ | nprobe=4 | 0.733 | 0.062 | 0.080 |
| IVF-PQ | nprobe=16 | 0.787 | 0.081 | 0.098 |

![Recall vs p99 latency](reports/figures/latency_recall.png)

At 3.5k items the index is tiny, so exact search already costs 0.12 ms and HNSW's advantage is modest. The interesting result is the shape of the curve: HNSW at efSearch=64 keeps 97% recall at roughly exact-search latency, while IVF-PQ plateaus at 79% recall even at nprobe=16 — product quantization is the wrong trade-off at this scale, and the benchmark says so instead of assuming it.

### Two-tower ablation

| Variant | Val NDCG@10 | Test Recall@100 | Coverage@100 |
|---|---|---|---|
| Base (64d, logQ) | 0.0295 | 0.3422 | 0.871 |
| No logQ correction | 0.0156 | 0.2078 | 1.000 |
| Wide (128d, logQ) — default | 0.0310 | 0.3565 | 0.900 |

![Ablation](reports/figures/ablation.png)

Dropping the logQ correction costs ~39% of recall@100: in-batch negatives are sampled proportional to popularity, so without correcting the softmax the model learns popularity, not relevance. The wider model buys ~4% recall over the base while covering three more points of the catalogue, so 128d is the default.

### Training

![Two-tower training](reports/figures/training.png)

The validation NDCG peaks at epoch 5 and then falls while the training loss keeps dropping — classic overfitting on 6k users. Early stopping restores epoch 5. Training the two-tower takes ~134 s on 6 CPU cores; ALS takes ~5 s.

## Quickstart

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/). MovieLens-1M is downloaded automatically (~24 MB).

```bash
git clone https://github.com/imSheheryar/retrieval-lab.git
cd retrieval-lab

make setup     # .venv + CPU torch + editable install
make all       # data → ALS → two-tower → index → evaluation → OPE (~4 min on 6 cores)
make serve     # demo at http://localhost:8000
```

Step by step:

```bash
make data        # download + temporal split + OPE holdout
make als         # tune and fit the ALS baseline
make two-tower   # train the two-tower retrieval model
make index       # build HNSW and IVF-PQ indexes, benchmark them
make eval        # ranker, metrics, feature importance
make ope         # IPS / SNIPS / DR / SWITCH comparison
make figures     # reports/figures/*.png
```

All hyperparameters live in [`configs/default.yaml`](configs/default.yaml); every stage writes into `reports/results.json`.

### API

```bash
curl localhost:8000/health
curl "localhost:8000/recommend/0?k=5"   # HNSW retrieval + re-ranker
curl "localhost:8000/retrieve/0?k=5"    # retrieval only
```

The demo page at `/` lets you pick a user and compare retrieval against the full re-ranked list.

![Demo page](docs/figures/demo.png)

### Docker

```bash
make all                       # artifacts must exist on the host
docker compose up --build      # API on :8000
```

## Repository layout

```
configs/default.yaml          all hyperparameters and paths
src/retrievallab/
  data.py                     MovieLens download, temporal split, OPE holdout
  models/als.py               implicit-feedback ALS baseline
  models/two_tower.py         two-tower model + logQ sampled softmax
  models/ranker.py            feature builder + LightGBM LambdaRank
  retrieval/index.py          exact / HNSW / IVF-PQ indexes and benchmark
  eval/metrics.py             NDCG, recall, coverage, cluster bootstrap
  eval/ope.py                 position-biased simulator, IPS/SNIPS/DR/SWITCH
  serving/                    FastAPI service and demo page
pipelines/                    one module per stage, plus run_all.py
experiments/                  two-tower ablation and figure generation
tests/                        18 unit/integration tests
reports/                      results.json, ablation JSON, figures
```

## Design decisions

**Temporal leave-one-out, not a random split.** For each user the last interaction is the test query and the second-last is validation; everything before that is training data. A random split lets the model see the future, which inflates offline metrics in ways that never show up in production.

**The OPE holdout never enters training.** 20% of each user's remaining interactions are removed from the training matrix. The OPE simulator draws candidates from this holdout, so the target policy's actions are not the ones the model memorized. This is the cheapest way to respect the overlap assumption in a single-dataset setting.

**logQ correction.** In-batch negatives are sampled ∝ popularity^0.75, so the softmax denominator is biased toward popular items. Subtracting log q(item) from the logits (Yi et al., 2019) corrects the sampled-softmax gradient; the ablation shows what happens without it.

**Two-stage retrieval, one ranker.** The ranker receives the ALS score, the two-tower score, their per-query z-scores and ranks, plus popularity, mean rating, release year, genre overlap with the user's history, and user activity. Genre match is the single most important feature, which is a useful reminder that collaborative scores alone leave signal on the table.

**Bootstrap by user, not by interaction.** Interactions from the same user are correlated; resampling users gives honest intervals. All intervals in the tables are 95% cluster-bootstrap intervals over 6,034 users.

**SWITCH.** The SWITCH estimator chooses between IPS and DR per context by comparing their estimated variances and keeps the lower one; here it lands between the two and covers the truth in 100% of runs.

## One bug worth mentioning

While wiring up early stopping I noticed the validation NDCG at the best epoch (0.0326) did not match the restored model's score (0.0310). The cause: the user's history vector was built from the item embeddings at the *start* of the epoch, while the user tower was evaluated after the update — a stale-feature bug that made the early-stopping decision on a slightly different model than the one being saved.

The fix is two lines (recompute the history mean at evaluation time), and the reported numbers now come from the model that is actually served. I left this in the README because it is the kind of silent inconsistency that makes "reproducible" ML results not reproduce.

## Tests and CI

```bash
make test   # 18 passed
make lint   # ruff: All checks passed
```

CI runs lint and the full test suite on every push (Python 3.12, CPU torch). The tests cover the data split (no leakage), metric edge cases (ties, empty rankings, bootstrap), the FAISS index wrapper, the two-tower training loop (loss decreases, logQ changes gradients), the OPE estimators (IPS/DR recover a known ground truth on synthetic data), and the API (with a fake service, so no artifacts are needed).

## Limitations, and what I would add at production scale

- **Scale.** 3,533 items is small enough that exact search is competitive and HNSW's recall/latency trade-off is compressed. At 10M+ items the index choice becomes the dominant engineering decision; I would benchmark ScaNN, DiskANN and a sharded HNSW.
- **Synthetic OPE.** The simulator assumes uniform logging over 200 candidates and a known position-bias curve. Real logs have unknown propensities and confounded exposure; I would log propensities explicitly and validate with an online A/B test or interleaving.
- **Binary relevance.** Rating ≥ 4 throws away the preference order within positives; a graded-relevance or dwell-time objective would be more realistic.
- **One split.** A single temporal split has high variance; production evaluation would use multiple rolling windows and report the distribution across them.
- **Batch-only.** No streaming updates, feature store, or online learning. A production system needs fresh features (recent interactions dominate), incremental index updates, and drift monitoring.
- **Single objective.** NDCG ignores diversity, freshness and business constraints; a production ranker would be multi-objective with constrained optimization.

## References

- Covington, Adams & Sargin (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys.
- Yi et al. (2019). *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys.
- Hu, Koren & Volinsky (2008). *Collaborative Filtering for Implicit Feedback Datasets.* ICDM.
- Burges (2010). *From RankNet to LambdaRank to LambdaMART: An Overview.* MSR-TR-2010-82.
- Dudík, Langford & Li (2011). *Doubly Robust Policy Evaluation and Learning.* ICML.
- Wang, Kveton, Srikant & Bui (2017). *Off-policy Evaluation for Slate Recommendation.* NeurIPS.

## License

MIT — see [LICENSE](LICENSE).
