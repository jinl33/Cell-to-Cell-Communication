"""Affinity-weighted multi-head graph attention."""

from __future__ import annotations

import torch
from torch import Tensor, nn

try:
    from torch_geometric.nn import MessagePassing
except ImportError:
    MessagePassing = nn.Module  # type: ignore[misc,assignment]


class AffinityGATLayer(MessagePassing):
    """GATv2-style layer whose logits include ``beta * log(affinity + eps)``.

    ``last_attention`` is an ``[E, heads]`` tensor aligned with ``edge_index``
    and can be exported after inference with :meth:`export_attention`.
    """

    def __init__(self, in_channels: int, out_channels: int, heads: int = 4,
                 concat: bool = True, dropout: float = 0.0, eps: float = 1e-8) -> None:
        if MessagePassing is not nn.Module:
            super().__init__(aggr="add", node_dim=0)
        else:
            super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = nn.Dropout(dropout)
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(heads, in_channels, out_channels))
        self.att = nn.Parameter(torch.empty(heads, 2 * out_channels))
        self.beta = nn.Parameter(torch.ones(heads))
        output_channels = out_channels * heads if concat else out_channels
        self.bias = nn.Parameter(torch.zeros(output_channels))
        self.reset_parameters()
        self.last_attention: Tensor | None = None

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.att.view(self.heads, 2, self.out_channels))
        nn.init.ones_(self.beta)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor,
                return_attention: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        edge_attr = edge_attr.reshape(-1).to(dtype=x.dtype, device=x.device)
        if edge_attr.numel() != edge_index.shape[1]:
            raise ValueError("edge_attr must contain one affinity per edge")
        projected = torch.einsum("ni,hio->nho", x, self.weight)
        source, target = edge_index[0], edge_index[1]
        pair = torch.cat((projected[source], projected[target]), dim=-1)
        logits = torch.nn.functional.leaky_relu(
            (pair * self.att.unsqueeze(0)).sum(dim=-1)
            + torch.log(edge_attr.clamp_min(self.eps)).unsqueeze(-1) * self.beta,
            negative_slope=0.2,
        )
        alpha = torch.zeros_like(logits)
        for node in target.unique(sorted=False):
            mask = target == node
            alpha[mask] = torch.softmax(logits[mask], dim=0)
        alpha = self.dropout(alpha)
        messages = projected[source] * alpha.unsqueeze(-1)
        output = torch.zeros(x.shape[0], self.heads, self.out_channels, device=x.device, dtype=x.dtype)
        output.index_add_(0, target, messages)
        output = output.reshape(x.shape[0], -1) if self.concat else output.mean(dim=1)
        output = output + self.bias
        self.last_attention = alpha.detach()
        return (output, alpha) if return_attention else output

    def export_attention(self) -> Tensor:
        """Return detached edge attention, or fail clearly before inference."""
        if self.last_attention is None:
            raise RuntimeError("No attention available; run the layer once first")
        return self.last_attention.clone()