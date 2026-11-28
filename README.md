# Graph-Based Fraud Detection on the Elliptic Bitcoin Dataset

Do graph neural networks actually beat tabular models for detecting illicit Bitcoin transactions? This project compares **logistic regression, random forest, XGBoost, GCN, GraphSAGE and an XGBoost + GraphSAGE hybrid** on the Elliptic dataset under a strict **temporal split**, then breaks down *where* and *why* the models fail.

**Short answer:** no. A well-configured XGBoost on node features alone was the best model (illicit F1 0.74). GraphSAGE clearly beat GCN (0.60 vs 0.47), but neither caught up with the trees. And every model collapsed after the dark-market shutdown at time step 43 (F1 0.84 → 0.03), so the real problem is concept drift, not model capacity.

**Also on Databricks.** The tabular pipeline is rebuilt in PySpark on Databricks (Delta tables, Spark ML, MLflow) in [`databricks/`](databricks/). It reproduces these results (Spark GBT F1 0.724 vs XGBoost 0.742) and adds a walk-forward retraining experiment: see [finding 7](#findings).

## Dataset

[Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019):

| | |
|---|---|
| Nodes (transactions) | 203,769 |
| Edges (directed payment flows) | 234,355 |
| Time steps | 49, about two weeks apart; edges never cross time steps |
| Features | 93 local transaction features + 72 neighbourhood aggregates precomputed by Elliptic |
| Labels | 4,545 illicit (2%), 42,019 licit (21%), 157,205 unknown (77%) |

## Method

**Temporal split, not random.** Train on time steps 1–29, validate on 30–34, test on 35–49. A random split leaks future patterns into training and inflates scores. A temporal split is how a fraud model is actually deployed: it only ever sees the past.

| Split | Labelled nodes | Illicit share |
|---|---|---|
| Train (1–29) | 26,381 | 10.9% |
| Validation (30–34) | 3,513 | — |
| Test (35–49) | 16,670 | 6.5% |

**Fair thresholds.** Each model's decision threshold is the one that maximises illicit F1 on the **validation** steps. The test steps are never used for tuning.

**Models.** All runs use 3 seeds and report mean ± std.
- *Tabular:* logistic regression, random forest, XGBoost on (a) local features, (b) local + Elliptic aggregates, (c) local + aggregates + hand-built graph-structure features: in/out degree, PageRank, component size, clustering coefficient and neighbour mean degree, computed per time step and without labels, so there is no leakage.
- *GNNs:* 2-layer GCN and GraphSAGE (100 hidden units, dropout 0.3) in PyTorch Geometric, trained transductively on the undirected graph with class-weighted cross-entropy and early stopping on validation PR-AUC.
- *Hybrid:* XGBoost on all features plus the 100-d GraphSAGE node embeddings.

Edges never cross time steps, so GNNs are trained on the subgraph of steps 1–34 only. This gives the same result for 2-layer message passing at a fraction of the compute, and the trained model is then applied to the full graph.

## Results (test steps 35–49)

| Model | Illicit F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Logistic regression [local] | 0.390 ± 0.000 | 0.266 | 0.731 | 0.181 |
| Random forest [local] | 0.728 ± 0.001 | 0.829 | 0.649 | 0.746 |
| **XGBoost [local]** | **0.742 ± 0.013** | 0.814 | 0.683 | 0.772 |
| XGBoost [local + Elliptic aggregates] | 0.681 ± 0.022 | 0.628 | 0.745 | **0.795** |
| XGBoost + graph features [local + aggregates + structure] | 0.710 ± 0.026 | 0.683 | 0.741 | 0.793 |
| GCN [local] | 0.433 ± 0.012 | 0.355 | 0.558 | 0.484 |
| GCN [local + Elliptic aggregates] | 0.471 ± 0.042 | 0.600 | 0.390 | 0.446 |
| GraphSAGE [local] | 0.576 ± 0.034 | 0.571 | 0.608 | 0.569 |
| GraphSAGE [local + Elliptic aggregates] | 0.595 ± 0.034 | 0.608 | 0.583 | 0.569 |
| XGBoost + GraphSAGE embeddings [all] | 0.604 ± 0.049 | 0.651 | 0.564 | 0.651 |

PR-AUC is reported alongside F1 because only about 6.5% of test transactions are illicit. Accuracy would be about 93% for a model that never flags anything.

![Illicit F1 per test time step](results/f1_per_timestep.png)

## Findings

**1. Tree models beat GNNs on this dataset.** XGBoost on local features (F1 0.742) outperformed the best GNN by about 0.15 F1. This matches the original Elliptic paper, where a random forest (0.79) also beat GCN (0.63). Most of the useful signal sits in each transaction's own features, and gradient-boosted trees exploit that better than message passing does.

**2. GraphSAGE > GCN (0.60 vs 0.47 F1).** GraphSAGE keeps a node's own representation separate from the mean of its neighbours and concatenates the two. GCN blends a node with its neighbours through a single normalised average. Most transactions here have only one or two neighbours (median degree 1), so GCN's averaging dilutes the node's own, more informative, features.

**3. Better ranking did not mean better decisions.** Adding Elliptic's aggregates raised PR-AUC (0.772 → 0.795) but *lowered* F1 (0.742 → 0.681): recall rose and precision fell. The model ranks transactions better, but the threshold chosen on steps 30–34 no longer fits steps 35–49. Thresholds drift with the data, which argues for recalibrating them regularly in production.

**4. The GraphSAGE embeddings hurt the hybrid.** Adding the embeddings to XGBoost dropped F1 from 0.710 to 0.604. The embeddings were learned on steps 1–29 and carried that period's patterns into a later period where they no longer held.

**5. Every model breaks at the dark-market shutdown (step 43).** For the best model (XGBoost, seed-averaged predictions):

| Test steps | Illicit F1 |
|---|---|
| 35–42 | **0.838** |
| 43–49 | **0.034** |

Steps 43–49 contain only 15.6% of the test-set illicit transactions but 47.6% of all missed ones. No model in the table recovers, graph-based or not. After a major dark market closed, illicit actors changed behaviour, and a model trained only on earlier patterns couldn't see the new ones. This is the core lesson for production fraud systems: **monitor for drift and retrain**. Model architecture doesn't fix it.

**6. Graph position does not separate hits from misses.** Caught and missed illicit transactions have the same median degree (1). Near-isolated nodes are slightly *more* common among the caught (67%) than the missed (55%), which is consistent with graph context adding little here.

**7. Retraining with more data doesn't fix the collapse.** In the [Databricks version](databricks/), the Spark GBT was retrained every 3 steps on all labelled steps before each window (expanding window, threshold fixed):

| Approach | F1, steps 35–42 | F1, steps 43–49 | PR-AUC, steps 43–49 |
|---|---|---|---|
| Trained once on steps 1–29 | 0.828 | 0.008 | 0.030 |
| Retrained every 3 steps | **0.875** | 0.031 | 0.107 |

Retraining helps while the data still looks like the past, but not after the shutdown. PR-AUC stays low there too, so the model ranks the new illicit transactions badly; it isn't only a threshold problem. With an expanding window, the few post-shutdown steps are a tiny share of 40+ steps of training data, so the old patterns dominate.

## Limitations and next steps

- **Retraining under drift:** expanding-window retraining was tested (finding 7) and barely helped after step 43. Next: a sliding window or recency weighting so post-shutdown steps carry more weight, plus per-period threshold recalibration.
- **Attention over neighbours:** GAT, to weight informative neighbours rather than averaging them.
- **Richer graphs:** the [Elliptic++](https://github.com/git-disl/EllipticPlusPlus) wallet-address graph, which links transactions through the actors behind them, which is closer to how identity-fraud graphs work.
- Hyperparameters were set once and not searched. Results could move slightly with tuning, but the ranking and the step-43 collapse are far larger than tuning effects.

## Reproduce

```bash
pip install -r requirements.txt
# download the three CSVs from Kaggle into data/
python run_experiments.py --data data
```

Outputs go to `results/`: `results_table.md`, `metrics.csv`, `f1_per_timestep.png` and `analysis.json` (per-step F1 and error analysis). The full run takes about 45 minutes on a 2-core CPU, and trained-model outputs are cached in `results/cache/`, so re-runs are fast.

```
src/data.py            loading, label mapping, temporal train/val/test masks
src/graph_features.py  label-free structural features (degree, PageRank, components, clustering)
src/gnn.py             GCN / GraphSAGE model and training loop
run_experiments.py     all experiments, thresholds, tables, plot, error analysis
databricks/            PySpark + Spark ML + MLflow version for Databricks (see its README to run it)
```

## Reference

Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly Detection in Finance.
