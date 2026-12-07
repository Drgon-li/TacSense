"""Shared V4 model-layer contracts and numerical helpers.

This module is the model-layer source of truth for the frozen V4 observation
contract.  It deliberately contains no label logic: labels are owned by
``models.v4.formal_head`` and the frozen v2.1 collection registry.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from tacsense.constants import V4_WINDOW_FRAMES
from tacsense.layout import CANONICAL_TAXEL_COORDINATES

N_TAXELS = 96


def validate_v4_inputs(
    x_raw: Tensor,
    x_delta: Tensor | None = None,
    valid_mask: Tensor | None = None,
    coordinates: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Validate the common V4 encoder input contract.

    All supervised encoders accept raw tactile as the default input.  Delta is
    an explicit optional ablation and is never inferred or silently dropped.
    """
    if x_raw.ndim != 3 or x_raw.shape[-1] != N_TAXELS:
        raise ValueError(f"x_raw must have shape [B,T,{N_TAXELS}], got {tuple(x_raw.shape)}")
    if x_raw.shape[1] != V4_WINDOW_FRAMES:
        raise ValueError(f"V4 input must have exactly {V4_WINDOW_FRAMES} frames, got {x_raw.shape[1]}")
    if x_delta is not None and x_delta.shape != x_raw.shape:
        raise ValueError("x_delta must have the same shape as x_raw")
    if valid_mask is None:
        valid = torch.ones_like(x_raw, dtype=torch.bool)
    else:
        if valid_mask.shape != x_raw.shape:
            raise ValueError("valid_mask must have the same shape as x_raw")
        valid = valid_mask.bool()
    if coordinates is not None and coordinates.shape not in {(N_TAXELS, 2), (N_TAXELS, 3)}:
        raise ValueError("coordinates must have shape [96,2] or [96,3]")
    if not torch.isfinite(x_raw).all() or (x_delta is not None and not torch.isfinite(x_delta).all()):
        raise ValueError("V4 encoder inputs must be finite")
    return x_raw, x_delta, valid


def masked_mean(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    """Masked mean.  An all-false mask yields zeros instead of 0/0."""
    weights = mask.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


def masked_last(values: Tensor, valid: Tensor) -> Tensor:
    """Return the last valid token per sequence.

    ``values`` must be [N,L,D] and ``valid`` [N,L].  All-invalid sequences
    return the zero-masked first token, which is finite by construction.
    """
    if values.ndim != 3 or valid.ndim != 2:
        raise ValueError("masked_last expects values [N,L,D] and valid [N,L]")
    if values.shape[:2] != valid.shape:
        raise ValueError("masked_last values/valid shape mismatch")
    reversed_valid = valid.flip(dims=(1,))
    last_pos = reversed_valid.long().argmax(dim=1)
    indices = valid.shape[1] - 1 - last_pos
    indices = indices.clamp_min(0)
    index_tensor = indices.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, values.shape[-1])
    return values.gather(1, index_tensor).squeeze(1)


def safe_key_padding_mask(valid: Tensor) -> Tensor:
    """Convert a valid mask into an MHA padding mask without all-masked NaNs."""
    padding = ~valid.bool()
    all_padding = padding.all(dim=1)
    if all_padding.any():
        padding = padding.clone()
        padding[all_padding, 0] = False
    return padding


class LinearReadout128(nn.Module):
    """Project a branch representation to the fixed V4 z_global[128]."""

    def __init__(self, branch_dim: int) -> None:
        super().__init__()
        self.branch_dim = int(branch_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.branch_dim),
            nn.Linear(self.branch_dim, 128),
            nn.LayerNorm(128),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim == 3:
            features = features.mean(dim=1)
        return self.net(features)


def canonical_coordinates_tensor(dtype: torch.dtype | None = None) -> Tensor:
    """Return the frozen V4 8x12 / 1.2 mm canonical coordinate table."""
    tensor = torch.from_numpy(CANONICAL_TAXEL_COORDINATES.copy())
    return tensor.to(dtype=dtype) if dtype is not None else tensor
