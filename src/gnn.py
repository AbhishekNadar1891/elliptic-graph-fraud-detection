"""GCN and GraphSAGE node classifiers, trained full-batch on CPU."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import subgraph, to_undirected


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


def train_gnn(kind, x, edge_index, y, train_mask, val_mask, time_step, last_train_step=34,
              seed=0, epochs=300, lr=0.01, patience=8, eval_every=5):
    """Train with class-weighted cross-entropy; keep the checkpoint with the best validation PR-AUC.

    Payments are directed, but laundering signal flows both ways (who paid you and who
    you paid), so messages are passed over the undirected graph.

    Edges never cross time steps, so the test period (steps 35-49) is a separate set of
    components. Training therefore runs on the subgraph of steps 1-34 only, which is
    identical in result and much cheaper; the trained model is then applied to the full graph.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    ei_full = to_undirected(edge_index)
    keep = time_step <= last_train_step
    ei_tr, _ = subgraph(keep, ei_full, relabel_nodes=True, num_nodes=x.shape[0])
    x_tr, y_tr = x[keep], y[keep]
    tr, va = train_mask[keep], val_mask[keep]

    model = GNN(kind, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    ytr = y_tr[tr]
    pos_weight = (ytr == 0).sum().item() / max((ytr == 1).sum().item(), 1)
    weight = torch.tensor([1.0, pos_weight], dtype=torch.float32) ** 0.5  # soften the ~1:10 imbalance

    best, best_ap, since = None, -1.0, 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x_tr, ei_tr)[tr], ytr, weight=weight)
        loss.backward()
        opt.step()
        if epoch % eval_every:
            continue
        model.eval()
        with torch.no_grad():
            p = model(x_tr, ei_tr).softmax(1)[:, 1]
        ap = average_precision_score(y_tr[va].numpy(), p[va].numpy())
        if ap > best_ap:
            best_ap, best, since = ap, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= patience:
                break

    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        prob = model(x, ei_full).softmax(1)[:, 1].numpy()
        emb = model.embed(x, ei_full).numpy()
    return prob, emb, best_ap
