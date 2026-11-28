# Databricks / PySpark version

`elliptic_pyspark.ipynb` rebuilds the tabular half of this project as a Databricks pipeline.
`elliptic_pyspark_results.ipynb` is the same notebook with the outputs of the run reported below.

- **Bronze:** the three Kaggle CSVs loaded into Delta tables with an explicit schema.
- **Checks:** Spark SQL checks for row counts, label mix, orphan edges, and edges that cross time steps.
- **Silver:** degree and neighbour-degree features built with Spark joins, plus per-time-step PageRank, component size
  and clustering computed with a cogrouped Pandas UDF (`applyInPandas`, one time-step graph per task).
- **Models:** Spark ML logistic regression, random forest and gradient-boosted trees under the same temporal split
  (train 1–29, threshold on 30–34, test 35–49). Every run is logged to MLflow.
- **Gold:** per-step F1 in Spark SQL around the step-43 dark-market shutdown, plus a new **walk-forward retraining**
  experiment that tests whether retraining recovers performance after the shutdown.

Run on Databricks Free Edition, serverless compute, ML environment v6. All data checks passed: 203,769 transactions,
234,355 edges, 49 time steps, 0 orphan edges, 0 edges crossing time steps.

## Results (test steps 35–49, seed 0)

| Model | Illicit F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| **GBT [local]** | **0.724** | 0.789 | 0.669 | 0.754 |
| GBT + graph features [local + aggregates + structure] | 0.671 | 0.618 | 0.734 | 0.769 |
| Random forest [local] | 0.664 | 0.644 | 0.685 | 0.748 |
| GBT [local + Elliptic aggregates] | 0.614 | 0.515 | 0.761 | **0.778** |
| Logistic regression [local] | 0.374 | 0.251 | 0.735 | 0.174 |

**The original findings reproduce on Spark.**
- Spark GBT on local features (F1 0.724) lands within 0.02 of XGBoost (0.742).
- Adding Elliptic's aggregates again raises PR-AUC (0.754 → 0.778) but lowers F1 (0.724 → 0.614): better ranking, worse
  threshold fit on later steps.
- Random forest is lower than in scikit-learn (0.664 vs 0.728), mainly because tree depth is capped at 10 to stay
  within serverless model-size limits.

### Drift at the dark-market shutdown

| Test steps | Illicit F1 (GBT [local]) | Share of illicit | Share of missed |
|---|---|---|---|
| 35–42 | **0.828** | 84.4% | 53.2% |
| 43–49 | **0.008** | 15.6% | 46.8% |

Same collapse as the original (0.838 → 0.034). Steps 43–49 hold 15.6% of the illicit transactions but 46.8% of the misses.

![Illicit F1 per test step](results/f1_per_timestep_spark.png)

### Walk-forward retraining (new)

GBT [local] retrained every 3 steps on all labelled steps before the window, with the threshold fixed at the static
model's validation threshold.

| Approach | F1, steps 35–42 | PR-AUC, steps 35–42 | F1, steps 43–49 | PR-AUC, steps 43–49 |
|---|---|---|---|---|
| Static (trained once on 1–29) | 0.828 | 0.883 | 0.008 | 0.030 |
| Walk-forward retrained | **0.875** | **0.918** | 0.031 | 0.107 |

![Static vs walk-forward](results/walk_forward_vs_static.png)

**Retraining helps before the shutdown, not after it.**
- Before step 43, retraining on more recent data raises F1 from 0.828 to 0.875 and PR-AUC from 0.883 to 0.918.
- After step 43 it barely moves anything: F1 0.008 → 0.031, PR-AUC 0.030 → 0.107.
- PR-AUC stays low after step 43 even though it doesn't depend on the threshold. So the model ranks the new illicit
  transactions badly; this isn't just a threshold that drifted.
- A likely reason: with an expanding window, the 1–4 steps after the shutdown are a tiny slice of the 40+ steps of
  training data, so the old patterns dominate.
- Next to try: a sliding window or recency weighting, so post-shutdown steps carry more weight.
- The single spike at step 46 (F1 0.29) is noise: that step has only 2 illicit transactions.

## Run it yourself on Databricks Free Edition

1. Download the three CSVs from the [Kaggle Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
2. **Catalog** → `workspace` → create schema `elliptic` → create volume `raw` → upload the three CSVs.
3. **Workspace** → **Import** `elliptic_pyspark.ipynb`.
4. Connect **Serverless**. In the **Environment** panel pick an environment version of 4 or later (ML v6 was used here).
5. **Run all.** The run took about 35 minutes. Most of that is the eight GBT fits, about 4 minutes each.

If a GBT cell fails with `CONNECT_ML.CACHE_INVALID`, set `GBT_MAX_ITER = 50` in the setup cell and rerun.

## Differences from the scikit-learn version

- Spark's random forest and GBT use histogram splits and depth limits, so scores differ slightly from scikit-learn
  and XGBoost. Spark's `areaUnderPR` also interpolates the PR curve differently from scikit-learn's average precision.
- Thresholds are searched on a 400-point grid in one Spark aggregation, not on the exact PR curve.
- Results are from one seed. Set the `seeds` widget to `0,1,2` for mean ± std (three times slower).
- The GNNs stay in the PyTorch Geometric version. They don't benefit from Spark at this data size.
- Serverless runs on Spark Connect, so the notebook avoids RDDs, `sparkContext` and `.cache()`. Predictions are
  written to tables immediately after each fit, because a lazy prediction DataFrame depends on the model staying in
  Spark Connect's server-side ML cache.
