"""Local model construction, preprocessing and pretrained loading."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .encoders.cnn_lstm import CNNLSTMEncoder
from .encoders.dual import DualEncoder
from .layout import CANONICAL_LAYOUT_HASH


@dataclass(frozen=True)
class EncoderSpec:
    source: str
    parameters: int
    best_epoch: int
    checkpoint_sha256: str


MODELS = {
    "cnn_lstm_small": EncoderSpec("CNN-LSTM Small", 365632, 14, "d8e450254cee36b7a43fdd49f0e3cfaf2e53081de461310cb428e24595fddd79"),
    "cnn_lstm_large": EncoderSpec("CNN-LSTM Large", 1356240, 19, "9041aa93144541aa75b2582d4d0a356640cffb20cc395ac45dcb444ff2bb5695"),
    "tacsense_small": EncoderSpec("Dual Tiny", 356608, 12, "38b5bb6f0cad5deac3248e843e2e43a08d5cfad257c965af8a5255b05d56ba72"),
    "tacsense_large": EncoderSpec("Dual Base", 1360000, 31, "b30e80c08b28e3b6f037fcd4a8f8c6461d5c1311fe4d6fbbf6045fe990525525"),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_backbone(model_id: str) -> torch.nn.Module:
    if model_id == "cnn_lstm_small":
        return CNNLSTMEncoder(cnn_channels=64, lstm_hidden=128, lstm_layers=2)
    if model_id == "cnn_lstm_large":
        return CNNLSTMEncoder(cnn_channels=208, lstm_hidden=256, lstm_layers=3)
    if model_id == "tacsense_small":
        return DualEncoder(width=64)
    if model_id == "tacsense_large":
        return DualEncoder(width=128)
    raise ValueError(f"Unknown model ID {model_id!r}. Choose from {', '.join(MODELS)}")


class TactileEncoder(torch.nn.Module):
    """Encode physical normal forces in N as one 128-D token per array."""

    def __init__(self, backbone, normalizer):
        super().__init__()
        self.backbone = backbone
        if normalizer["layout_hash"] != CANONICAL_LAYOUT_HASH:
            raise ValueError("Normalizer layout does not match the canonical array")
        for field in ("mean", "std"):
            values = torch.as_tensor(normalizer[field], dtype=torch.float32)
            if values.shape != (96,) or not torch.isfinite(values).all():
                raise ValueError(f"Invalid tactile normalization {field}")
            if field == "std" and (values < 0).any():
                raise ValueError("Standard deviations must be nonnegative")
            self.register_buffer(field, values)

    def forward(self, force_n, valid_mask=None):
        if force_n.ndim != 3 or force_n.shape[1:] != (25, 96) or not len(force_n):
            raise ValueError("Expected a non-empty [B,25,96] force tensor")
        force_n = force_n.to(device=self.mean.device, dtype=self.mean.dtype)
        valid = torch.isfinite(force_n)
        if valid_mask is not None:
            if valid_mask.shape != force_n.shape or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be boolean and match force_n")
            valid = valid & valid_mask.to(device=force_n.device)
        safe = torch.where(valid, force_n, self.mean)
        values = (safe - self.mean) / self.std.clamp_min(1e-6)
        result = self.backbone(values, valid_mask=valid)
        return result if torch.is_tensor(result) else result.z_global


def create_encoder(model_id, *, normalizer_path, seed=0, device="cpu"):
    """Construct a randomly initialized encoder without fetching any weights."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        backbone = build_backbone(model_id)
    normalizer = json.loads(Path(normalizer_path).read_text(encoding="utf-8"))
    return TactileEncoder(backbone, normalizer).to(device)


def load_encoder(model_id, *, model_dir, device="cpu"):
    """Strictly load an encoder-only Safetensors bundle from a local directory."""
    directory = Path(model_dir) / model_id
    manifest = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    for key, path in {
        "weights_sha256": directory / "encoder.safetensors",
        "normalizer_sha256": directory / "normalization.json",
    }.items():
        if sha256_file(path) != manifest[key]:
            raise ValueError(f"Bundle hash mismatch for {path.name}")
    if manifest["model_id"] != model_id:
        raise ValueError("Bundle model ID mismatch")
    model = create_encoder(model_id, normalizer_path=directory / "normalization.json")
    model.backbone.load_state_dict(load_file(directory / "encoder.safetensors"), strict=True)
    return model.to(device).eval()
