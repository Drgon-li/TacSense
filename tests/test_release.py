"""Smoke tests for the shipped dataset, encoder bundles and collection."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tacsense.data import ThinDataset, read_episode_window
from tacsense.encoder import MODELS, create_encoder, load_encoder, sha256_file
from tacsense.training.native_model import load_native_model
from tacsense_collection.cli import PRESETS, write_episode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/data"
WEIGHTS = ROOT / "main/weights"


@pytest.mark.parametrize("model_id", tuple(MODELS))
def test_model_bundle(model_id):
    fresh = create_encoder(model_id, normalizer_path=DATA / "normalization.json", seed=42)
    second = create_encoder(model_id, normalizer_path=DATA / "normalization.json", seed=42)
    assert sum(p.numel() for p in fresh.parameters()) == MODELS[model_id].parameters
    assert all(torch.equal(a, b) for a, b in zip(fresh.parameters(), second.parameters(), strict=True))
    model = load_encoder(model_id, model_dir=WEIGHTS / "encoders")
    original = load_native_model(model_id, archive_dir=WEIGHTS / "original_checkpoints")
    assert all(torch.equal(a, b) for a, b in zip(
        model.backbone.state_dict().values(), original.encoder.state_dict().values(), strict=True,
    ))
    force = torch.zeros(3, 25, 96)
    force[0, 12:, 31:49] = 3e-4
    valid = torch.ones_like(force, dtype=torch.bool)
    valid[0, 4, :7] = False
    valid[2] = False
    changed = force.clone()
    changed[~valid] = float("nan")
    with torch.inference_mode():
        token = model(force, valid)
        assert token.shape == (3, 128)
        assert torch.isfinite(token).all()
        torch.testing.assert_close(token, model(changed, valid), rtol=0, atol=0)
        decoded = original(token, e1_token=token)
    assert len(decoded["ad"]) == 61
    assert decoded["e1_spatial_infill"].shape == (3, 25, 96)
    assert decoded["e3_change_logits"].shape == (3, 10, 96)


def test_dataset_manifest():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, metadata in manifest["files"].items():
        assert sha256_file(DATA / name) == metadata["sha256"]
    for split, expected in (("train", 906788), ("val", 260131)):
        dataset = ThinDataset(DATA, split)
        try:
            assert len(dataset) == expected
            for index in (0, len(dataset) // 2, len(dataset) - 1):
                row = dataset[index]
                assert row["force_n"].shape == row["valid_mask"].shape == (25, 96)
                assert row["targets"].shape == row["target_mask"].shape == (71,)
                assert np.isfinite(row["force_n"][row["valid_mask"]]).all()
        finally:
            dataset.close()


@pytest.mark.parametrize("preset", PRESETS)
def test_collected_episode(tmp_path, preset):
    path = tmp_path / "example.h5"
    quality = write_episode(path, preset, 0)
    force, valid = read_episode_window(path, 120)
    assert quality["contact_frames"] > 25
    assert valid.all() and force.max() > 0
    model = load_encoder("tacsense_large", model_dir=WEIGHTS / "encoders")
    with torch.inference_mode():
        token = model(torch.from_numpy(force)[None], torch.from_numpy(valid)[None])
    assert token.shape == (1, 128)
    assert torch.isfinite(token).all()
