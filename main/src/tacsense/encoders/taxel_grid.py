"""V4 8x12 / 1.2 mm taxel grid projection for CNN-style baselines.

This is the current V4 layout only.  The legacy V3 0.0042 m grid must not be
imported by V4 baselines.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from tacsense.layout import (
    CANONICAL_GRID_COLS,
    CANONICAL_GRID_ROWS,
    CANONICAL_TAXEL_COORDINATES,
)

V4_TAXEL_GRID_ROWS = CANONICAL_GRID_ROWS
V4_TAXEL_GRID_COLS = CANONICAL_GRID_COLS
V4_PITCH_M = 0.0012


def v4_frames_to_grid(x: Tensor) -> Tensor:
    """Map flat V4 taxel order (index = col*12 + row) to a 12x8 image."""
    *dims, _ = x.shape
    return x.reshape(*dims, V4_TAXEL_GRID_COLS, V4_TAXEL_GRID_ROWS).transpose(-2, -1)


class V4TaxelGridProjection(nn.Module):
    """Project raw tactile (and optional delta) into a V4 12x8 grid."""

    def __init__(self, use_delta: bool = False):
        super().__init__()
        self.use_delta = bool(use_delta)
        self.register_buffer(
            "canonical_coordinates",
            torch.from_numpy(CANONICAL_TAXEL_COORDINATES.copy()),
            persistent=True,
        )

    @property
    def input_channels(self) -> int:
        return 2 if self.use_delta else 1

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (V4_TAXEL_GRID_ROWS, V4_TAXEL_GRID_COLS)

    @property
    def pitch_m(self) -> float:
        return V4_PITCH_M

    def forward(self, x_raw: Tensor, x_delta: Tensor | None = None) -> Tensor:
        channels = [v4_frames_to_grid(x_raw)]
        if self.use_delta and x_delta is not None:
            channels.append(v4_frames_to_grid(x_delta))
        return torch.stack(channels, dim=2)
