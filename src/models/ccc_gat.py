"""Multi-layer CCC graph attention model with interpretable edge extraction."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .gat_layer import AffinityGATLayer


class CCCGAT(nn.Module):
    """Stacked affinity-aware GAT with a node-level communication score head."""

    def __init__(self, in_channels: int, hidden_channels: int = 16, heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        layers = []
        current = in_channels
        for layer_index in range(num_layers):
            is_last = layer_index == num_layers - 1
            layer = AffinityGATLayer(current, hidden_channels, heads=heads,
                                     concat=not is_last, dropout=dropout)
            layers.append(layer)
            current = hidden_channels * heads if not is_last else hidden_channels
        self.layers = nn.ModuleList(layers)
        self.classifier = nn.Linear(current, 1)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> tuple[Tensor, Tensor]:
        attentions = []
        for layer in self.layers:
            x, alpha = layer(x, edge_index, edge_attr, return_attention=True)
            attentions.append(alpha)
            x = torch.relu(x)
        return self.classifier(x).squeeze(-1), torch.stack(attentions)

    def top_communication_paths(self, edge_index: Tensor, attentions: Tensor, top_k: int = 10) -> list[dict[str, float | int]]:
        """Return top edges ranked by mean attention in the final layer."""
        scores = attentions[-1].mean(dim=-1)
        indices = torch.argsort(scores, descending=True)[:top_k]
        return [{"source": int(edge_index[0, i]), "target": int(edge_index[1, i]), "attention": float(scores[i])}
                for i in indices]