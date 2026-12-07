---
pretty_name: TacSense V5 Simulated Tactile Sequences
tags:
- robotics
- tactile
- simulation
---

# TacSense V5 dataset

This dataset packages the simulated V4.1 Thin v2_r3 train and validation splits. Each tactile array reports 96 normal-force channels sampled at 30 Hz.

| Split | Episodes | Indexed windows |
|---|---:|---:|
| Train | 3,042 | 906,788 |
| Validation | 823 | 260,131 |

The versioned file manifest is in [data/manifest.json](data/manifest.json). Five HDF5 shards store per-episode tactile frames, timestamps, observation-validity bits, A–D targets and target-validity bits. SQLite indexes the split, episode, content group and window range. Window starts and anchors are inclusive. Targets are read at the anchor. All rows retain the source split and order.

Install the `tacsense[data]` package from the accompanying source repository for indexed training reads:

```python
from tacsense.data import ThinDataset

dataset = ThinDataset("dataset/data", "train")
row = dataset[0]
print(row["force_n"].shape, row["valid_mask"].shape)
dataset.close()
```

The label schema defines 61 registry entries, including 58 actively trained entries. Axial orientation is one semantic task stored as two regression components. The schema lists the disabled tasks. Masked-off entries carry no supervision. `normalization.json` and `target_statistics.json` come from the frozen training split.

A small Parquet file in `preview/` is for browsing. HDF5 and SQLite hold the training data. Hugging Face users can obtain them with `snapshot_download(repo_id=<published ID>, repo_type="dataset", revision=<published revision>, local_dir="tacsense-data")` and open `tacsense-data/data` using the reader above.

The data come from controlled MuJoCo contact simulations. Hardware calibration, final IID/OOD targets and private steward data are outside this dataset. Dataset license is pending rights-holder approval.
