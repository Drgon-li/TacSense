"""V4 CNN-LSTM baseline.

Self-contained V4 implementation using the frozen 8x12 / 1.2 mm taxel grid.
It no longer imports the legacy V3 grid with the old 4.2 mm pitch.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import validate_v4_inputs
from .outputs import V4EncoderOutput
from .taxel_grid import V4TaxelGridProjection


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = _gn(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _gn(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        out = self.norm1(self.conv1(x))
        out = F.gelu(out)
        out = self.norm2(self.conv2(out))
        out = F.gelu(out)
        return residual + out


class CNNLSTMEncoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 128,
        cnn_channels: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.1,
        use_delta: bool = False,
    ) -> None:
        super().__init__()
        self.use_delta = bool(use_delta)
        self.grid_proj = V4TaxelGridProjection(use_delta=self.use_delta)
        in_ch = self.grid_proj.input_channels
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            _gn(32),
            nn.GELU(),
            nn.Conv2d(32, cnn_channels, 3, padding=1),
            _gn(cnn_channels),
            nn.GELU(),
            ResidualConvBlock(cnn_channels),
            nn.AdaptiveAvgPool2d(1),
        )
        self.frame_proj = nn.Linear(cnn_channels, lstm_hidden)
        self.lstm = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=d_model,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=False,
            batch_first=True,
        )
        self._output_dim = d_model

    def forward(
        self,
        x_raw: Tensor,
        x_delta: Tensor | None = None,
        valid_mask: Tensor | None = None,
        coordinates: Tensor | None = None,
    ) -> V4EncoderOutput:
        x_raw, x_delta, valid = validate_v4_inputs(x_raw, x_delta, valid_mask, coordinates)
        x_raw = x_raw * valid.to(x_raw.dtype)
        if self.use_delta:
            if x_delta is None:
                raise ValueError("CNNLSTMEncoder requires x_delta when use_delta=True")
            x_delta = x_delta * valid.to(x_delta.dtype)
        else:
            x_delta = None
        batch, frames, _ = x_raw.shape
        grid = self.grid_proj(x_raw, x_delta)
        grid_bt = grid.reshape(batch * frames, *grid.shape[2:])
        frame_feat = self.cnn(grid_bt).squeeze(-1).squeeze(-1)
        frame_feat = self.frame_proj(frame_feat).reshape(batch, frames, -1)
        frame_valid = valid.any(dim=-1)
        lengths = frame_valid.sum(dim=1)

        # LSTM state must advance only on valid frames.  Compress each sample's
        # valid frame features before packing so interior holes cannot change
        # the recurrent state.  All-invalid samples are excluded from the LSTM
        # entirely, then restored as strict zeros.  This changes no parameters
        # or state-dict keys.
        nonempty = lengths > 0
        temporal_tokens = frame_feat.new_zeros(batch, frames, self._output_dim)
        z_global = frame_feat.new_zeros(batch, self._output_dim)
        if nonempty.any():
            valid_frame_feat = frame_feat[nonempty]
            valid_frame_mask = frame_valid[nonempty]
            valid_lengths = lengths[nonempty]
            compact_mask = (
                torch.arange(frames, device=frame_feat.device).unsqueeze(0)
                < valid_lengths.unsqueeze(1)
            )
            compact_feat = frame_feat.new_zeros(
                valid_frame_feat.shape[0], frames, frame_feat.shape[-1]
            )
            compact_feat[compact_mask] = valid_frame_feat[valid_frame_mask]
            packed = pack_padded_sequence(
                compact_feat,
                valid_lengths.to(device="cpu"),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_tokens, _ = self.lstm(packed)
            compact_tokens, _ = pad_packed_sequence(
                packed_tokens,
                batch_first=True,
                total_length=frames,
            )
            temporal_tokens[frame_valid] = compact_tokens[compact_mask]
            last_compact = compact_tokens[
                torch.arange(valid_lengths.shape[0], device=frame_feat.device),
                valid_lengths - 1,
            ]
            z_global[nonempty] = last_compact
        return V4EncoderOutput(
            z_global=z_global,
            temporal_tokens=temporal_tokens,
            diagnostics={
                "baseline": "v4_cnn_lstm",
                "valid_frame_count": lengths,
            },
        )
