"""Reconstruct the archived V4.1 model from its full tensor state."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from ..encoder import build_backbone, sha256_file, TactileEncoder
from .native_decoder import V41LevelEDecoder
from .readout import V4FormalMultiTaskHead
from .registry import V4_REGISTRY_ID_V2_2


class NativeV41Model(torch.nn.Module):
    """Original encoder and readouts with the checkpoint's state key layout."""

    def __init__(self, model_id):
        super().__init__()
        self.encoder = build_backbone(model_id)
        self.formal_head = V4FormalMultiTaskHead(dropout=0.1, registry_id=V4_REGISTRY_ID_V2_2)
        self.level_e_decoder = V41LevelEDecoder(profile="small")

    def encode(self, force_n, valid_mask, *, normalizer):
        return TactileEncoder(self.encoder, normalizer).to(force_n.device)(force_n, valid_mask)

    def forward(self, token, *, e1_token=None):
        return {
            "ad": self.formal_head(token),
            **self.level_e_decoder(z_e1=e1_token, z_e3=token),
        }


def load_native_model(model_id, *, archive_dir, device="cpu"):
    directory = Path(archive_dir) / model_id
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    weights = directory / "model_state.safetensors"
    if metadata["model_id"] != model_id or metadata["sha256"] != sha256_file(weights):
        raise ValueError("Archived model identity or hash mismatch")
    model = NativeV41Model(model_id)
    model.load_state_dict(load_file(weights), strict=True)
    return model.to(device).eval()
