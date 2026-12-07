"""V4 frame-to-time branch.

This is the current V4 branch implementation used by TacSense V4Dual and by
V4FrameOnlyEncoder.  It is independent of the legacy
``FrameToTimeTransformer`` (50-frame / V3-head contract).
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from tacsense.constants import V4_WINDOW_FRAMES

from .common import masked_mean, safe_key_padding_mask, validate_v4_inputs


class V4FrameBranch(nn.Module):
    """Encode one tactile frame per temporal token, then masked-mean pool."""

    def __init__(
        self,
        *,
        input_dim: int = 96,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
        use_delta: bool = False,
    ) -> None:
        super().__init__()
        if int(input_dim) != 96:
            raise ValueError("V4FrameBranch requires input_dim=96")
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.input_dim = 96
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.use_delta = bool(use_delta)

        feature_dim = self.input_dim * (2 if self.use_delta else 1)
        self.input_projection = nn.Sequential(
            nn.Linear(feature_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, V4_WINDOW_FRAMES, self.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=ffn_dim or 4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer, num_layers=self.num_layers, norm=nn.LayerNorm(self.d_model)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.input_projection:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(
        self,
        x_raw: Tensor,
        x_delta: Tensor | None = None,
        valid_mask: Tensor | None = None,
        coordinates: Tensor | None = None,
    ) -> dict[str, Any]:
        del coordinates
        x_raw, x_delta, valid = validate_v4_inputs(x_raw, x_delta, valid_mask)
        if self.use_delta:
            if x_delta is None:
                raise ValueError("V4FrameBranch requires x_delta when use_delta=True")
            features = torch.cat([x_raw, x_delta], dim=-1)
            features = features * torch.cat([valid, valid], dim=-1).to(features.dtype)
        else:
            features = x_raw * valid.to(x_raw.dtype)

        tokens = self.input_projection(features)
        tokens = tokens + self.position_embedding[:, : tokens.shape[1]]
        frame_valid = valid.any(dim=-1)
        encoded = self.temporal_encoder(
            tokens, src_key_padding_mask=safe_key_padding_mask(frame_valid)
        )
        return {
            "temporal_tokens": encoded,
            "z_branch": masked_mean(encoded, frame_valid, dim=1),
        }
