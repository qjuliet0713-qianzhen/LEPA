"""Stage-I detector and the released context-deviation alignment module."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNConv(nn.Module):
    """Dependency-light equivalent of PyG's default unweighted GCNConv.

    The parameter names (`lin.weight` and `bias`) intentionally match
    `torch_geometric.nn.GCNConv`, so the paper checkpoints load unchanged.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, features: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = features.size(0)
        source, target = edge_index[0], edge_index[1]
        loop_mask = source == target
        present_loops = source[loop_mask]
        missing = torch.ones(num_nodes, dtype=torch.bool, device=features.device)
        missing[present_loops] = False
        loop_nodes = torch.arange(num_nodes, device=features.device)[missing]
        source = torch.cat((source, loop_nodes))
        target = torch.cat((target, loop_nodes))

        degree = torch.zeros(
            num_nodes, dtype=features.dtype, device=features.device
        )
        degree.index_add_(0, target, torch.ones_like(target, dtype=features.dtype))
        inverse_sqrt = degree.clamp(min=1.0).pow(-0.5)
        normalization = inverse_sqrt[source] * inverse_sqrt[target]

        transformed = self.lin(features)
        output = torch.zeros(
            num_nodes,
            transformed.size(1),
            dtype=transformed.dtype,
            device=transformed.device,
        )
        output.index_add_(
            0, target, transformed[source] * normalization.unsqueeze(-1)
        )
        return output + self.bias


def _neighbor_mean(values: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    num_nodes = values.size(0)
    aggregate = torch.zeros_like(values)
    count = torch.zeros(num_nodes, 1, device=values.device, dtype=values.dtype)
    src, dst = edge_index[0], edge_index[1]
    aggregate.index_add_(0, dst, values[src])
    count.index_add_(0, dst, torch.ones(dst.size(0), 1, device=values.device,
                                       dtype=values.dtype))
    return aggregate / count.clamp(min=1.0)


class ContextDeviationFusion(nn.Module):
    """Preference-conditioned modulation of the context-deviation component."""

    def __init__(self, hidden_dim: int, preference_dim: int = 2) -> None:
        super().__init__()
        # Names match the research checkpoints and the released diagnostics.
        self.m2_ctx = nn.Linear(hidden_dim, hidden_dim)
        self.m2_phi = nn.Linear(preference_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        # Zero initialization makes the inserted module an exact identity map.
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, hidden: torch.Tensor, preference: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        context = self.m2_ctx(_neighbor_mean(hidden, edge_index))
        denominator = context.square().sum(dim=-1, keepdim=True) + 1e-6
        parallel = ((hidden * context).sum(dim=-1, keepdim=True) / denominator) * context
        deviation = hidden - parallel
        gate = 2.0 * torch.sigmoid(self.m2_phi(preference))
        fused = parallel + gate * deviation
        normalized = self.out_norm(fused)
        beta = self.alpha
        return (1.0 - beta) * hidden + beta * normalized


class BilinearDiscriminator(nn.Module):
    def __init__(self, hidden_dim: int, negative_samples: int = 1) -> None:
        super().__init__()
        self.f_k = nn.Bilinear(hidden_dim, hidden_dim, 1)
        self.negative_samples = negative_samples
        nn.init.xavier_uniform_(self.f_k.weight)
        if self.f_k.bias is not None:
            nn.init.zeros_(self.f_k.bias)

    def forward(self, context: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        scores = [self.f_k(node, context)]
        for _ in range(self.negative_samples):
            permutation = torch.randperm(context.size(0), device=context.device)
            scores.append(self.f_k(node, context[permutation]))
        return torch.cat(scores)


class GraphConvModel(nn.Module):
    """Residual two-layer GCN with optional context-deviation fusion."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, dropout: float = 0.2,
                 fusion_mode: str = "none", pref_dim: int = 2) -> None:
        super().__init__()
        if fusion_mode not in {"none", "m2", "context_deviation"}:
            raise ValueError(f"Unsupported release fusion mode: {fusion_mode}")
        self.dropout = dropout
        self.fusion_mode = fusion_mode
        self.fusion = (
            ContextDeviationFusion(hidden_dim, pref_dim)
            if fusion_mode != "none" else None
        )
        self._pref = None

        self.proj = nn.Linear(in_dim, hidden_dim)
        self.conv_layers = nn.ModuleList(
            GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)
        )
        self.linear = nn.Linear(hidden_dim, out_dim)
        self.linear1 = nn.Linear(in_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, out_dim)
        self.disc = BilinearDiscriminator(out_dim, negative_samples=1)
        self.act = nn.PReLU()

    def set_pref(self, preference: torch.Tensor | None) -> None:
        self._pref = preference

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = F.dropout(features, p=self.dropout, training=self.training)
        hidden = self.proj(hidden)
        if self.fusion is not None and self._pref is not None:
            hidden = self.fusion(hidden, self._pref.to(hidden.device), edge_index)
        for layer in self.conv_layers:
            residual = hidden
            hidden = F.leaky_relu(layer(hidden, edge_index) + residual)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.act(self.linear(hidden))

    def encode_nodes(self, features: torch.Tensor, node_index: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear2(self.linear1(features[node_index])))

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor,
                center_index: torch.Tensor, context_index: torch.Tensor):
        graph_context = self.encode(features, edge_index)
        context_batch = graph_context[context_index].mean(dim=1)
        node_batch = self.encode_nodes(features, center_index)
        logits = (
            self.disc(context_batch, node_batch)
            + self.disc(node_batch, context_batch)
        ) / 2.0
        return logits, node_batch, context_batch


def freeze_backbone(model: GraphConvModel) -> int:
    """Freeze all Stage-I parameters and return the number of trainable parameters."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("fusion."))
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)
