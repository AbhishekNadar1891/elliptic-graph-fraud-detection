| Model | Illicit F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Logistic regression [local] | 0.390 ± 0.000 | 0.266 | 0.731 | 0.181 |
| Random forest [local] | 0.728 ± 0.001 | 0.829 | 0.649 | 0.746 |
| XGBoost [local] | 0.742 ± 0.013 | 0.814 | 0.683 | 0.772 |
| XGBoost [local + Elliptic aggregates] | 0.681 ± 0.022 | 0.628 | 0.745 | 0.795 |
| XGBoost + graph features [local + aggregates + structure] | 0.710 ± 0.026 | 0.683 | 0.741 | 0.793 |
| GCN [local] | 0.433 ± 0.012 | 0.355 | 0.558 | 0.484 |
| GCN [local + Elliptic aggregates] | 0.471 ± 0.042 | 0.600 | 0.390 | 0.446 |
| GraphSAGE [local] | 0.576 ± 0.034 | 0.571 | 0.608 | 0.569 |
| GraphSAGE [local + Elliptic aggregates] | 0.595 ± 0.034 | 0.608 | 0.583 | 0.569 |
| XGBoost + GraphSAGE embeddings [all] | 0.604 ± 0.049 | 0.651 | 0.564 | 0.651 |
