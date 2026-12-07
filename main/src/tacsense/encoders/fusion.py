"""Multi-summary query pooling and V4 transformer fusion."""
from __future__ import annotations
import torch
from torch import Tensor, nn

from .common import safe_key_padding_mask


class SummaryQueryPool(nn.Module):
    def __init__(self, dim: int, query_count: int = 4, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("summary pooling dim must be divisible by heads")
        self.query_count = int(query_count)
        self.dim = int(dim)
        self.queries = nn.Parameter(torch.zeros(1, self.query_count, self.dim))
        self.attention = nn.MultiheadAttention(self.dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(self.dim)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, tokens: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if tokens.ndim != 3:
            raise ValueError("summary tokens require [B,L,D]")
        batch = tokens.shape[0]
        query = self.queries.expand(batch, -1, -1)
        key_padding = None if valid is None else safe_key_padding_mask(valid)
        pooled, weights = self.attention(query, tokens, tokens, key_padding_mask=key_padding, need_weights=True, average_attn_weights=False)
        return self.norm(query + pooled), weights


class SummaryTransformerFusion(nn.Module):
    def __init__(
        self,
        branch_dim: int,
        fusion_dim: int,
        *,
        query_count: int = 4,
        heads: int = 4,
        ffn_dim: int = 512,
        layers: int = 1,
        dropout: float = 0.0,
        use_base_residual: bool = True,
    ) -> None:
        super().__init__()
        if fusion_dim % heads:
            raise ValueError("fusion_dim must be divisible by heads")
        self.branch_dim = int(branch_dim)
        self.fusion_dim = int(fusion_dim)
        self.query_count = int(query_count)
        self.token_count = 2 * self.query_count + 1
        self.use_base_residual = bool(use_base_residual)
        self.temporal_projection = nn.Linear(branch_dim, fusion_dim)
        self.spatial_projection = nn.Linear(branch_dim, fusion_dim)
        self.global_token = nn.Parameter(torch.zeros(1, 1, fusion_dim))
        self.modality_embedding = nn.Parameter(torch.zeros(1, self.token_count, fusion_dim))
        self.index_embedding = nn.Parameter(torch.zeros(1, self.token_count, fusion_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(fusion_dim))
        self.base_projection = nn.Sequential(
            nn.Linear(2 * fusion_dim, fusion_dim), nn.GELU(), nn.LayerNorm(fusion_dim)
        )
        self.output_projection = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, 128), nn.LayerNorm(128))
        nn.init.trunc_normal_(self.global_token, std=0.02)
        nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        nn.init.trunc_normal_(self.index_embedding, std=0.02)

    def forward(self, temporal_summary_tokens: Tensor, spatial_summary_tokens: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if temporal_summary_tokens.ndim != 3 or spatial_summary_tokens.ndim != 3:
            raise ValueError("summary inputs require [B,Q,D]")
        temporal = self.temporal_projection(temporal_summary_tokens)
        spatial = self.spatial_projection(spatial_summary_tokens)
        batch = temporal.shape[0]
        global_token = self.global_token.expand(batch, -1, -1)
        tokens = torch.cat([global_token, temporal, spatial], dim=1)
        tokens = tokens + self.modality_embedding + self.index_embedding
        fused = self.encoder(tokens)
        fused_global = fused[:, 0]
        if self.use_base_residual:
            base = self.base_projection(torch.cat([temporal.mean(dim=1), spatial.mean(dim=1)], dim=-1))
            fused_global = fused_global + base
        z_global = self.output_projection(fused_global)
        return z_global, {
            "fusion_tokens": fused,
            "fusion_token_count": torch.tensor(self.token_count, device=tokens.device),
            "temporal_summary_norm": temporal.norm(dim=-1).mean(),
            "spatial_summary_norm": spatial.norm(dim=-1).mean(),
        }
