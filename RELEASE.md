# V5 release candidate

The local workspace contains three sections. `main` is the code and training entry point, `dataset` packages the downloadable dataset, and `collection` contains the scene and recorder.

| Asset | Planned destination |
|---|---|
| Python packages, examples, documentation and tests | Public source repository |
| HDF5 shards, SQLite index, schemas, statistics and Parquet preview | Hugging Face Dataset repository |
| Encoder bundles and complete archived model tensor states | Hugging Face Model repository |

The Git source tree tracks schemas, configuration and checksum manifests. HDF5, SQLite and Safetensors payloads travel with their dedicated Hub repositories. The local workspace already contains the payloads. Release cards will link the final code, dataset and model revisions when the repositories are published.

The `main` branch contains the integrated source tree and training entry point. The `dataset` and `collection` branches expose their respective sections at the branch root. Stage the complete dataset directory for the Hub Dataset repository and the complete `main/weights` directory for the Hub Model repository.

## Validation

- Four pretrained bundles strictly load on CPU. The four randomly initialized encoder variants also match their declared parameter counts.
- All four pretrained encoders match their source V4.1 CPU FP32 outputs bit for bit on 48 windows. Complete archived model tensors match the source, and their native readout outputs match as well.
- All five train/validation shards and the index match the source SHA256. The 48 sampled windows retained identical tactile, observation validity, target and target-validity values.
- All three collection presets pass headless write/read and token generation.
- The packaged A–D trainer ran a two-update CPU check for each variant and wrote weights. The CNN-LSTM Small output also passed reload.

## Publication

Approve licenses for source code, simulation assets, trained weights and dataset. Assign public repository identifiers, then bind and verify fixed revisions. The model and dataset cards omit a license until the corresponding distribution terms are approved.
