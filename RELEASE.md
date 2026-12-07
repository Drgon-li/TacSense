# TacSense V5.0.0 release notes

TacSense V5.0.0 contains four tactile encoder architectures and their training and inference tools, a labeled simulation dataset, and a standalone MuJoCo collector.

| Asset | Distribution | Availability |
|---|---|---|
| Python packages, examples, documentation and tests | [Drgon-li/TacSense](https://github.com/Drgon-li/TacSense) | Source release |
| HDF5 shards, SQLite index, schemas, statistics and Parquet preview | [flyingTeng/TacSense_Dataset](https://huggingface.co/datasets/flyingTeng/TacSense_Dataset/tree/5a7c79d4c4f5e7a5829f0145942a5964fe0e9a6d) | Published at `5a7c79d4c4f5e7a5829f0145942a5964fe0e9a6d` |
| Encoder bundles and complete archived model tensor states | [Drgon-li/TacSense](https://github.com/Drgon-li/TacSense), `main/weights/` | Included in the source checkout |

The Git source tree includes schemas, configuration, checksum manifests, the bundled demo and eight Safetensors files. The full HDF5 and SQLite dataset ships separately through Hugging Face. The dataset card includes a download command pinned to the release snapshot.

The `main` branch contains the integrated source tree and training entry point. The `dataset` and `collection` branches expose their respective sections at the branch root.

## Validation

- Four pretrained bundles strictly load on CPU. The four randomly initialized encoder variants also match their declared parameter counts.
- All four pretrained encoders match their source V4.1 CPU FP32 outputs bit for bit on 48 windows. Complete archived model tensors match the source, and their native readout outputs match as well.
- All five train/validation shards and the index match the source SHA256. The 48 sampled windows retained identical tactile, observation validity, target and target-validity values.
- All three collection presets pass headless write/read and token generation.
- The packaged A–D trainer ran a two-update CPU check for each variant and wrote weights. The CNN-LSTM Small output also passed reload.

## Publication

| Asset | License status | Where to record the approved terms |
|---|---|---|
| Project-owned source code and training tools | Apache-2.0 | Root `LICENSE` and `main/pyproject.toml` |
| Collector code and project-owned procedural scenes | Apache-2.0 | `collection/LICENSE` and `collection/pyproject.toml` |
| Bundled simulation demo | CC BY 4.0 | `examples/LICENSE` and demo documentation |
| Pretrained encoders and original model tensor states | CC BY 4.0 | [Weight license](main/weights/LICENSE) and [model card](main/weights/README.md) |
| Complete simulation dataset and labels | CC BY 4.0 | `dataset/LICENSE` and dataset-card metadata |
| Paper figures and video thumbnails under `assets/readme/` | Documentation display | [Copyright and attribution notice](assets/readme/NOTICE) |

The GitHub quick start uses the bundled demonstration episode and runs on CPU.
