# TacSense encoders

| Model ID | Encoder | Parameters | Source best epoch |
|---|---|---:|---:|
| `cnn_lstm_small` | CNN-LSTM Small | 365,632 | 14 |
| `cnn_lstm_large` | CNN-LSTM Large | 1,356,240 | 19 |
| `tacsense_small` | TacSense Dual Tiny | 356,608 | 12 |
| `tacsense_large` | TacSense Dual Base | 1,360,000 | 31 |

All weights originate from the V4.1 Small Decoder training group. Small and Large in the table describe the encoder. CNN-LSTM applies a spatial CNN per frame followed by a recurrent encoder. TacSense uses a frame-to-time branch and a taxel-to-time-and-space branch, with learned summary queries and transformer fusion.

## Inference and model construction

From a fresh GitHub checkout, run the bundled example from the repository root:

```bash
python -m pip install './main[model,data]'
tacsense-encode --model tacsense_small --random-init --seed 42 \
  --normalizer dataset/data/normalization.json --episode examples/load-release.h5 --anchor 120
```

```python
import torch
from tacsense.encoder import build_backbone, create_encoder

backbone = build_backbone("cnn_lstm_small")
fresh = create_encoder("tacsense_small", normalizer_path="dataset/data/normalization.json", seed=42)
fresh.eval()
force_n = torch.zeros(1, 25, 96)
valid = torch.ones_like(force_n, dtype=torch.bool)
with torch.inference_mode():
    token = fresh(force_n, valid)
```

The wrapper accepts 25 frames sampled at 30 Hz, with 96 normal-force readings in newtons. It applies the bundled per-taxel training normalization. Valid zero force represents a real observation of no contact. Invalid or nonfinite entries are masked. Downstream users should use the observation mask to identify an entirely missing history. The flat taxel index is `column * 12 + row`; see the dataset layout for coordinates and spacing.

## Train or fine-tune

Download the complete dataset from its [distribution location](../dataset/README.md) before running this command. Replace `tacsense-data/data` with the unpacked data directory.

```bash
python -m pip install './main[train]'
tacsense-train --model cnn_lstm_small --dataset tacsense-data/data --config-dir main/configs --output runs --device cpu --batch-size 4 --epochs 1 --limit-batches 2
```

To initialize from a bundled encoder, add `--pretrained main/weights/encoders`. The training command uses the masked V4.1 A–D targets and common A–D loss. Its output includes encoder and readout Safetensors. The packaged recipe is an A–D supervised starter. The measured pretrained results come from the V4.1 A–D + E1 + E3 campaign, which used additional auxiliary sampling and optimization.

## Original models and pretrained weights

- `weights/encoders/<model_id>/` contains the inference weights, configuration and normalization.
- `weights/original_checkpoints/<model_id>/` contains all tensors from the V4.1 best model in Safetensors format, including native A–D heads and E1/E3 decoder. The archived state also includes the inactive decoder parameters needed for strict compatibility. Use `tacsense.training.native_model.load_native_model` to load it. Its `forward` accepts a token for the A–D/E3 readouts and an optional token from a spatially masked view for E1.
- Historical optimizer state, RNG snapshots and training history are kept in the source research archive. The V5 Safetensors files preserve the full model state for inference and initialization. They do not contain the optimizer state needed to resume the historical run.

[Model card](weights/README.md) documents provenance and scope.

The GitHub checkout includes all eight Safetensors files. To run pretrained inference from the repository root:

```bash
tacsense-encode --model tacsense_small --model-dir main/weights/encoders \
  --episode examples/load-release.h5 --anchor 120
```

In Python, pass `model_dir="main/weights/encoders"` to `load_encoder`. Use the matching Git revision for the source and weights.
