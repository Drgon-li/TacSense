"""Shared encoder output."""
from __future__ import annotations

from dataclasses import dataclass, field
from torch import Tensor

@dataclass
class V4EncoderOutput:
    z_global: Tensor
    temporal_tokens: Tensor | None = None
    spatial_tokens: Tensor | None = None
    diagnostics: dict[str, Tensor | float | int] = field(default_factory=dict)
