"""Hand-crafted graph-structure features for the tabular models.

None of these use labels, so they cannot leak test-set information. They are
computed per time step because the graph is disconnected across time.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import torch


def structural_features(edge_index: torch.Tensor, time_step: torch.Tensor) -> pd.DataFrame:
    n = time_step.numel()
    src, dst = edge_index.numpy()
    out_deg = np.bincount(src, minlength=n)
    in_deg = np.bincount(dst, minlength=n)

    pagerank = np.zeros(n)
    comp_size = np.zeros(n)
    clustering = np.zeros(n)
    ts = time_step.numpy()
    for t in np.unique(ts):
        nodes = np.flatnonzero(ts == t)
        keep = np.isin(src, nodes)
        g = nx.DiGraph()
        g.add_nodes_from(nodes)
        g.add_edges_from(zip(src[keep], dst[keep]))
        for node, score in nx.pagerank(g, alpha=0.85).items():
            pagerank[node] = score * len(nodes)  # rescale so 1.0 = average node
        ug = g.to_undirected()
        for comp in nx.connected_components(ug):
            comp_size[list(comp)] = len(comp)
        for node, c in nx.clustering(ug).items():
            clustering[node] = c

    # mean in/out degree of neighbours: hubs that feed many small wallets look different
    deg = in_deg + out_deg
    nbr_deg_sum = np.bincount(src, weights=deg[dst], minlength=n) + np.bincount(dst, weights=deg[src], minlength=n)
    nbr_mean_deg = np.divide(nbr_deg_sum, deg, out=np.zeros(n), where=deg > 0)

    return pd.DataFrame(
        {
            "g_in_degree": in_deg,
            "g_out_degree": out_deg,
            "g_pagerank": pagerank,
            "g_component_size": np.log1p(comp_size),
            "g_clustering": clustering,
            "g_neighbour_mean_degree": nbr_mean_deg,
        }
    )
