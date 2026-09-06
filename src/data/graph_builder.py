"""Construct cell-cell graphs from expression summaries and prior affinities."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def build_cell_graph(
    node_features: torch.Tensor,
    source: Iterable[int],
    target: Iterable[int],
    affinity: Iterable[float] | torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build a validated graph payload consumable by :class:`CCCGAT`.

    Edges are directed source-to-target so attention is normalized over incoming
    neighbors, matching ligand-to-receptor message flow.
    """
    if node_features.ndim != 2:
        raise ValueError("node_features must have shape [num_nodes, num_features]")
    edge_index = torch.tensor([list(source), list(target)], dtype=torch.long)
    edge_attr = torch.as_tensor(affinity, dtype=node_features.dtype)
    if edge_index.shape[1] != edge_attr.numel():
        raise ValueError("source, target, and affinity must contain the same number of edges")
    if edge_index.numel() and int(edge_index.max()) >= node_features.shape[0]:
        raise ValueError("edge index references a node outside node_features")
    return {"x": node_features, "edge_index": edge_index, "edge_attr": edge_attr}