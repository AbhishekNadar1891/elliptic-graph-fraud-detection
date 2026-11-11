"""Load the Elliptic Bitcoin dataset and build a PyTorch Geometric graph.

Dataset facts (Weber et al., 2019):
  * 203,769 transactions (nodes), 234,355 directed payment flows (edges)
  * 49 time steps, each roughly two weeks apart. Edges never cross time steps,
    so every time step is its own disconnected graph.
  * 166 features per node: column 0 is the time step, the next 93 are local
    transaction features, the last 72 are pre-aggregated 1-hop neighbourhood
    features computed by Elliptic.
  * Labels: 1 = illicit (~2%), 2 = licit (~21%), unknown (~77%).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

N_LOCAL = 93  # local features after the time-step column
TRAIN_LAST_STEP = 34  # temporal split used in the original paper: train 1-34, test 35-49


@dataclass
class EllipticData:
    graph: Data  # PyG graph over all 203k nodes (labelled + unlabelled)
    frame: pd.DataFrame  # one row per node: txId, time_step, y (1 illicit, 0 licit, -1 unknown)
    local_cols: list[str]
    agg_cols: list[str]


def load(data_dir: str | Path) -> EllipticData:
    data_dir = Path(data_dir)
    feats = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")

    local_cols = [f"local_{i}" for i in range(N_LOCAL)]
    agg_cols = [f"agg_{i}" for i in range(feats.shape[1] - 2 - N_LOCAL)]
    feats.columns = ["txId", "time_step", *local_cols, *agg_cols]

    df = feats.merge(classes, on="txId", how="left").copy()
    df["y"] = df["class"].map({"1": 1, "2": 0, "unknown": -1}).astype(int)
    df = df.drop(columns="class").reset_index(drop=True)

    idx = pd.Series(np.arange(len(df)), index=df["txId"])
    src = idx.loc[edges["txId1"]].to_numpy()
    dst = idx.loc[edges["txId2"]].to_numpy()

    graph = Data(
        x=torch.tensor(df[local_cols + agg_cols].to_numpy(), dtype=torch.float32),
        edge_index=torch.tensor(np.vstack([src, dst]), dtype=torch.long),
        y=torch.tensor(df["y"].to_numpy(), dtype=torch.long),
        time_step=torch.tensor(df["time_step"].to_numpy(), dtype=torch.long),
    )
    return EllipticData(graph, df[["txId", "time_step", "y"]].copy(), local_cols, agg_cols)


def temporal_masks(frame: pd.DataFrame, val_steps: int = 5):
    """Train / validation / test masks over *labelled* nodes only.

    Train: steps 1..(34 - val_steps); validation: the last `val_steps` training steps
    (used only for early stopping); test: steps 35..49. Splitting by time, not at
    random, mimics deployment: the model only ever sees the past.
    """
    labelled = frame["y"].to_numpy() >= 0
    t = frame["time_step"].to_numpy()
    train = labelled & (t <= TRAIN_LAST_STEP - val_steps)
    val = labelled & (t > TRAIN_LAST_STEP - val_steps) & (t <= TRAIN_LAST_STEP)
    test = labelled & (t > TRAIN_LAST_STEP)
    return train, val, test
