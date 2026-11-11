"""Run every experiment and write results/ (metrics, tables, plots).

    python run_experiments.py --data data/

Each model is trained with 3 seeds; tables report mean ± std on the held-out
time steps 35-49. The decision threshold for every model is the one that
maximises illicit-class F1 on the validation steps (30-34), never on test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import load, temporal_masks
from src.gnn import train_gnn
from src.graph_features import structural_features

SEEDS = [0, 1, 2]
OUT = Path("results")


CACHE = OUT / "cache"


def cached(key, fn):
    """Store each trained model's outputs so a re-run only trains what is missing."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (key.replace(" ", "_").replace("+", "plus") + ".npz")
    if f.exists():
        z = np.load(f)
        return (z["p"], z["emb"]) if "emb" in z else z["p"]
    out = fn()
    if isinstance(out, tuple):
        np.savez_compressed(f, p=out[0], emb=out[1])
    else:
        np.savez_compressed(f, p=out)
    return out


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "pr_auc": average_precision_score(y, p),
    }


def tabular(kind, seed):
    if kind == "logreg":
        return LogisticRegression(max_iter=2000, C=0.5)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, max_features=50, n_jobs=-1, random_state=seed)
    return XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
        tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="aucpr",
    )


def main(data_dir):
    OUT.mkdir(exist_ok=True)
    d = load(data_dir)
    train, val, test = temporal_masks(d.frame)
    fit = train | val  # tabular models: fit on 1-29, pick threshold on 30-34, refit is not used
    y = d.frame["y"].to_numpy()
    t = d.frame["time_step"].to_numpy()
    print(f"labelled nodes  train {train.sum()}  val {val.sum()}  test {test.sum()}")
    print(f"illicit share   train {y[train].mean():.3f}  test {y[test].mean():.3f}")

    print("computing graph structural features ...")
    g = structural_features(d.graph.edge_index, d.graph.time_step)
    X_all = d.graph.x.numpy()
    X_local = X_all[:, : len(d.local_cols)]
    X_graph = np.hstack([X_all, g.to_numpy()])

    preds, rows = {}, []

    def record(name, feats, p_list, thr_list):
        per_seed = [scores(y[test], p[test], th) for p, th in zip(p_list, thr_list)]
        row = {"model": name, "features": feats}
        for k in per_seed[0]:
            v = np.array([s[k] for s in per_seed])
            row[k], row[k + "_std"] = float(v.mean()), float(v.std())
        rows.append(row)
        preds[name] = (np.mean(p_list, axis=0), float(np.mean(thr_list)))
        print(f"  {name:<34} F1 {row['f1']:.3f}±{row['f1_std']:.3f}  PR-AUC {row['pr_auc']:.3f}")

    # ---------- tabular baselines ----------
    for name, kind, X, feats in [
        ("Logistic regression", "logreg", X_local, "local"),
        ("Random forest", "rf", X_local, "local"),
        ("XGBoost", "xgb", X_local, "local"),
        ("XGBoost", "xgb", X_all, "local + Elliptic aggregates"),
        ("XGBoost + graph features", "xgb", X_graph, "local + aggregates + structure"),
    ]:
        sc = StandardScaler().fit(X[train])
        Xs = sc.transform(X)
        ps, ths = [], []
        for s in SEEDS if kind != "logreg" else [0]:
            p = cached(f"{kind}_{feats}_{s}", lambda: tabular(kind, s).fit(Xs[train], y[train]).predict_proba(Xs)[:, 1])
            ps.append(p)
            ths.append(best_threshold(y[val], p[val]))
        record(f"{name} [{feats}]", feats, ps, ths)

    # ---------- GNNs (transductive: all 203k nodes in the graph, loss only on labelled train nodes) ----------
    y_t = torch.tensor(np.where(y < 0, 0, y))
    tr, va = torch.tensor(train), torch.tensor(val)
    embeddings = {}
    for kind, label in [("gcn", "GCN"), ("sage", "GraphSAGE")]:
        for X, feats in [(X_local, "local"), (X_all, "local + Elliptic aggregates")]:
            x = torch.tensor(StandardScaler().fit(X[train]).transform(X), dtype=torch.float32)
            ps, ths, embs = [], [], []
            for s in SEEDS:
                p, emb = cached(f"{kind}_{feats}_{s}", lambda: train_gnn(kind, x, d.graph.edge_index, y_t, tr, va, d.graph.time_step, seed=s)[:2])
                ps.append(p)
                ths.append(best_threshold(y[val], p[val]))
                embs.append(emb)
            record(f"{label} [{feats}]", feats, ps, ths)
            embeddings[(kind, feats)] = embs

    # ---------- hybrid: XGBoost on features + GraphSAGE embeddings ----------
    ps, ths = [], []
    for s, emb in zip(SEEDS, embeddings[("sage", "local + Elliptic aggregates")]):
        X = StandardScaler().fit(X_graph[train]).transform(X_graph)
        Xh = np.hstack([X, emb])
        m = tabular("xgb", s).fit(Xh[train], y[train])
        p = m.predict_proba(Xh)[:, 1]
        ps.append(p)
        ths.append(best_threshold(y[val], p[val]))
    record("XGBoost + GraphSAGE embeddings [all]", "all + SAGE embeddings", ps, ths)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    write_markdown(table)
    per_step = plot_per_timestep(preds, y, t, test)
    errors = error_analysis(preds, y, t, test, g)
    json.dump({"per_step_f1": per_step, "error_analysis": errors}, open(OUT / "analysis.json", "w"), indent=2)


def write_markdown(table):
    lines = ["| Model | Illicit F1 | Precision | Recall | PR-AUC |", "|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(
            f"| {r.model} | {r.f1:.3f} ± {r.f1_std:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.pr_auc:.3f} |"
        )
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n")


def plot_per_timestep(preds, y, t, test):
    keep = [k for k in preds if k.startswith(("XGBoost + graph", "GraphSAGE [local + E", "GCN [local + E", "XGBoost + GraphSAGE"))]
    steps = range(35, 50)
    out = {}
    plt.figure(figsize=(9, 4.5))
    for k in keep:
        p, th = preds[k]
        f1s = []
        for s in steps:
            m = test & (t == s)
            f1s.append(f1_score(y[m], (p[m] >= th).astype(int), zero_division=0))
        out[k] = dict(zip(map(int, steps), map(float, f1s)))
        plt.plot(list(steps), f1s, marker="o", label=k)
    plt.axvline(42.5, color="grey", ls="--", lw=1)
    plt.text(42.7, 0.95, "dark-market\nshutdown", fontsize=8, va="top", color="grey")
    plt.ylim(0, 1)
    plt.xlabel("time step (test)")
    plt.ylabel("illicit F1")
    plt.title("Illicit F1 per test time step")
    plt.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(OUT / "f1_per_timestep.png", dpi=150)
    return out


def error_analysis(preds, y, t, test, g):
    """Where does the best model miss illicit transactions?"""
    best = max(preds, key=lambda k: f1_score(y[test], (preds[k][0][test] >= preds[k][1]).astype(int)))
    p, th = preds[best]
    illicit = test & (y == 1)
    caught = illicit & (p >= th)
    missed = illicit & (p < th)
    deg = g["g_in_degree"].to_numpy() + g["g_out_degree"].to_numpy()
    res = {
        "model": best,
        "illicit_in_test": int(illicit.sum()),
        "missed": int(missed.sum()),
        "missed_share_from_step_43": float((missed & (t >= 43)).sum() / max(missed.sum(), 1)),
        "illicit_share_from_step_43": float((illicit & (t >= 43)).sum() / max(illicit.sum(), 1)),
        "f1_steps_35_42": float(f1_score(y[test & (t < 43)], (p[test & (t < 43)] >= th).astype(int))),
        "f1_steps_43_49": float(f1_score(y[test & (t >= 43)], (p[test & (t >= 43)] >= th).astype(int))),
        "median_degree_caught": float(np.median(deg[caught])) if caught.any() else None,
        "median_degree_missed": float(np.median(deg[missed])) if missed.any() else None,
        "isolated_share_caught": float((deg[caught] <= 1).mean()) if caught.any() else None,
        "isolated_share_missed": float((deg[missed] <= 1).mean()) if missed.any() else None,
    }
    print("error analysis:", json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    main(ap.parse_args().data)
