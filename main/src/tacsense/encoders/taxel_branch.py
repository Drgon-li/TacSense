"""V4 taxel-to-time branch with canonical coordinate geometry.

Differences from the legacy ``TaxelToTimeTransformer``:
- exact V4 25-frame contract;
- raw-only default, delta is explicit;
- learnable taxel ID embedding is summed with a learned projection of the
  frozen V4 8x12 / 1.2 mm canonical coordinates;
- per-taxel temporal representation uses learned query pooling combined with
  the last valid temporal feature instead of a plain 25-frame mean.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from tacsense.constants import V4_WINDOW_FRAMES
from tacsense.layout import CANONICAL_TAXEL_COORDINATES

from .common import (
    masked_last,
    masked_mean,
    safe_key_padding_mask,
    validate_v4_inputs,
)


class TemporalQueryPool(nn.Module):
    """One learned query per taxel temporal sequence."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = int(d_model)
        self.query = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.attention = nn.MultiheadAttention(
            self.d_model, int(num_heads), dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(self.d_model)
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[:2] != valid.shape:
            raise ValueError("TemporalQueryPool expects tokens [N,T,D] and valid [N,T]")
        query = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attention(
            query,
            tokens,
            tokens,
            key_padding_mask=safe_key_padding_mask(valid),
            need_weights=False,
        )
        return self.norm(query + pooled).squeeze(1)


class V4TaxelBranch(nn.Module):
    """Per-taxel temporal encoder followed by coordinate-aware spatial attention."""

    def __init__(
        self,
        *,
        input_dim: int = 96,
        d_model: int = 128,
        num_heads: int = 4,
        temporal_num_layers: int = 1,
        spatial_num_layers: int = 1,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
        use_delta: bool = False,
    ) -> None:
        super().__init__()
        if int(input_dim) != 96:
            raise ValueError("V4TaxelBranch requires input_dim=96")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.input_dim = 96
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.temporal_num_layers = int(temporal_num_layers)
        self.spatial_num_layers = int(spatial_num_layers)
        self.use_delta = bool(use_delta)

        channel_dim = 2 if self.use_delta else 1
        feedforward = ffn_dim or 4 * self.d_model
        self.channel_projection = nn.Sequential(
            nn.Linear(channel_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.temporal_position_embedding = nn.Parameter(
            torch.zeros(1, V4_WINDOW_FRAMES, self.d_model)
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer, num_layers=self.temporal_num_layers, norm=nn.LayerNorm(self.d_model)
        )
        self.temporal_query_pool = TemporalQueryPool(self.d_model, self.num_heads, dropout)
        self.temporal_summary_projection = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.taxel_id_embedding = nn.Parameter(torch.zeros(1, self.input_dim, self.d_model))
        self.coordinate_projection = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.register_buffer(
            "canonical_coordinates",
            torch.from_numpy(CANONICAL_TAXEL_COORDINATES.copy()),
            persistent=True,
        )

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(
            spatial_layer, num_layers=self.spatial_num_layers, norm=nn.LayerNorm(self.d_model)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        projection = self.channel_projection[0]
        if isinstance(projection, nn.Linear):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)
        nn.init.trunc_normal_(self.temporal_position_embedding, std=0.02)
        nn.init.trunc_normal_(self.taxel_id_embedding, std=0.02)
        for module in self.coordinate_projection:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _coordinate_tokens(self, coordinates: Tensor | None) -> Tensor:
        coords = self.canonical_coordinates
        if coordinates is not None:
            coords = coordinates[:, :2].to(coords)
        return self.coordinate_projection(coords).unsqueeze(0)

    def forward(
        self,
        x_raw: Tensor,
        x_delta: Tensor | None = None,
        valid_mask: Tensor | None = None,
        coordinates: Tensor | None = None,
    ) -> dict[str, Any]:
        x_raw, x_delta, valid = validate_v4_inputs(x_raw, x_delta, valid_mask, coordinates)
        if self.use_delta:
            if x_delta is None:
                raise ValueError("V4TaxelBranch requires x_delta when use_delta=True")
            features = torch.stack([x_raw, x_delta], dim=-1)
            features = features * valid.unsqueeze(-1).to(features.dtype)
        else:
            features = (x_raw * valid.to(x_raw.dtype)).unsqueeze(-1)

        batch, frames, taxels, _ = features.shape
        temporal = features.permute(0, 2, 1, 3).reshape(batch * taxels, frames, -1)
        temporal_valid = valid.permute(0, 2, 1).reshape(batch * taxels, frames)

        temporal_tokens = self.channel_projection(temporal)
        temporal_tokens = temporal_tokens + self.temporal_position_embedding[:, :frames]
        temporal_tokens = self.temporal_encoder(
            temporal_tokens,
            src_key_padding_mask=safe_key_padding_mask(temporal_valid),
        )
        temporal_tokens = temporal_tokens * temporal_valid.unsqueeze(-1).to(temporal_tokens.dtype)

        pooled = self.temporal_query_pool(temporal_tokens, temporal_valid)
        latest = masked_last(temporal_tokens, temporal_valid)
        taxel_summary = self.temporal_summary_projection(
            torch.cat([latest, pooled], dim=-1)
        ).reshape(batch, taxels, self.d_model)

        taxel_tokens = (
            taxel_summary
            + self.taxel_id_embedding
            + self._coordinate_tokens(coordinates)
        )
        taxel_valid = valid.any(dim=1)
        spatial = self.spatial_encoder(
            taxel_tokens,
            src_key_padding_mask=safe_key_padding_mask(taxel_valid),
        )
        spatial = spatial * taxel_valid.unsqueeze(-1).to(spatial.dtype)
        return {
            "taxel_tokens": spatial,
            "z_branch": masked_mean(spatial, taxel_valid, dim=1),
        }
