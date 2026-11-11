"""GCN and GraphSAGE node classifiers, trained full-batch on CPU."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import to_undirected


class GNN(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 100, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        conv = {"gcn": GCNConv, "sage": SAGEConv}[kind]
        dims = [in_dim] + [hidden] * layers
        self.convs = nn.ModuleList(conv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden, 2)
        self.dropout = dropout

    def embed(self, x, edge_index):
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), self.dropout, self.training)
        return x

    def forward(self, x, edge_index):
        return self.head(self.embed(x, edge_index))


def train_gnn(kind, x, edge_index, y, train_mask, val_mask, seed=0, epochs=400, lr=0.005, patience=60):
    """Train with class-weighted cross-entropy; keep the epoch with the best validation PR-AUC.

    Payments are directed, but money-laundering signal flows both ways (who paid you
    and who you paid), so messages are passed over the undirected graph.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    ei = to_undirected(edge_index)
    model = GNN(kind, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    ytr = y[train_mask]
    pos_weight = (ytr == 0).sum().item() / max((ytr == 1).sum().item(), 1)
    weight = torch.tensor([1.0, pos_weight], dtype=torch.float32) ** 0.5  # soften the 1:10 imbalance

    best, best_ap, since = None, -1.0, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei)[train_mask], ytr, weight=weight)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            p = model(x, ei).softmax(1)[:, 1]
        ap = average_precision_score(y[val_mask].numpy(), p[val_mask].numpy())
        if ap > best_ap:
            best_ap, best, since = ap, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= patience:
                break

    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        prob = model(x, ei).softmax(1)[:, 1].numpy()
        emb = model.embed(x, ei).numpy()
    return prob, emb, best_ap
