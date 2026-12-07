---
pretty_name: TacSense V5 Simulated Tactile Sequences
license: cc-by-4.0
tags:
- robotics
- tactile
- simulation
configs:
- config_name: default
  data_files:
  - split: preview
    path: preview/sample.parquet
---

# TacSense V5 dataset

This dataset packages the simulated V4.1 Thin v2_r3 train and validation splits. Each tactile array reports 96 normal-force channels sampled at 30 Hz.

| Split | Episodes | Indexed windows | Collection protocols |
|---|---:|---:|---:|
| Train | 3,042 | 906,788 | 30 (D00–D29) |
| Validation | 823 | 260,131 | 25 |

The versioned file manifest is in [data/manifest.json](data/manifest.json). Five HDF5 shards store per-episode tactile frames, timestamps, observation-validity bits, A–D targets and target-validity bits. SQLite indexes the split, episode, content group and window range. Window starts and anchors are inclusive. Targets are read at the anchor. All rows retain the source split and order.

Install the `tacsense[data]` package from the accompanying source repository and download the complete dataset before indexed training reads:

```python
from tacsense.data import ThinDataset

dataset = ThinDataset("tacsense-data/data", "train")
row = dataset[0]
print(row["force_n"].shape, row["valid_mask"].shape)
dataset.close()
```

The [label schema](data/label_schema.json) defines 61 registry entries, including 58 actively trained entries. Merging the two axial orientation components gives 57 semantic evaluation tasks. Masked-off entries carry no supervision. `normalization.json` and `target_statistics.json` come from the frozen training split.

The Hub viewer opens [preview/sample.parquet](preview/sample.parquet). For training, use the full HDF5 and SQLite payload. The GitHub checkout includes a standalone episode for the encoder demo.

Download the [V5.0.0 dataset snapshot](https://huggingface.co/datasets/flyingTeng/TacSense_Dataset/tree/5a7c79d4c4f5e7a5829f0145942a5964fe0e9a6d) and pass `tacsense-data/data` to the reader above.

```bash
python -m pip install 'huggingface_hub>=0.34,<2'
hf download flyingTeng/TacSense_Dataset --repo-type dataset \
  --revision 5a7c79d4c4f5e7a5829f0145942a5964fe0e9a6d --local-dir tacsense-data
```

The data come from controlled MuJoCo contact simulations. Hardware calibration, final IID/OOD targets and private steward data are outside this dataset. The simulation data and labels are licensed under [CC BY 4.0](LICENSE). Please attribute the TacSense contributors and cite the [CableVLA project](https://drgon-li.github.io/CableVLA/) when redistributing the data.

The preview-generation script is licensed separately under [Apache-2.0](LICENSE-APACHE-2.0).
