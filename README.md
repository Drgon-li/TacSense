# TacSense V5

[简体中文](README.zh-CN.md) · [CableVLA Paper Project Page](https://drgon-li.github.io/CableVLA/) · [Dataset on Hugging Face](https://huggingface.co/datasets/flyingTeng/TacSense_Dataset)

TacSense is the tactile encoder in [CableVLA](https://drgon-li.github.io/CableVLA/). Its two branches capture complementary aspects of local contact: **the geometry of the contact patch and how it evolves over time**. The frame branch embeds each force map and tracks how the whole-array contact pattern evolves. The taxel branch models each taxel's temporal response before exchanging information across taxel positions, capturing contact location, shape and local changes. The two branches fuse 25 frames of normal force at 30 Hz from a 96-taxel array into one 128-dimensional token per array. Simulated contact states, events and auxiliary tactile targets provide training supervision. Inference uses tactile history and its observation-validity mask.

![TacSense architecture showing the whole-frame and taxel branches, fusion and training objectives](assets/readme/tacsense-architecture.png)

*CableVLA Fig. 3. The multi-array panel shows how the policy uses a shared encoder for two tactile arrays.*

## Comparison with other encoders

![Capability radar comparing TacSense with CNN-LSTM, TCN and Temporal Transformer](assets/readme/tacsense-capability-radar.webp)

*CableVLA Fig. 5. Five models are compared across six tactile capability families under jointly trained heads, a frozen linear probe and a frozen MLP2 probe. Scores are normalized separately for each protocol.*

Original metrics on V4.1 public validation: [Jointly trained heads](assets/readme/radar-formal-raw.png) · [Frozen Linear](assets/readme/radar-linear-raw.png) · [Frozen MLP2](assets/readme/radar-mlp2-raw.png).

## Simulation collection videos

These clips are from the formal simulation campaign, which registered 30 protocols (D00–D29), including slip transitions, rolling, contact loss and recovery, and multi-contact load transfer. Click a thumbnail to open the original video on the project page.

| Normal loading and unloading | Translation and rotation | Contact loss and recontact |
| :---: | :---: | :---: |
| [![Normal loading and unloading](assets/readme/tacsense-normal-loading.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-normal-loading.mp4) | [![Translation and rotation](assets/readme/tacsense-translation-rotation.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-translation-rotation.mp4) | [![Contact loss and recontact](assets/readme/tacsense-loss-recontact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-loss-recontact.mp4) |

| Partial edge contact | Partial corner contact | Dynamic multi-contact |
| :---: | :---: | :---: |
| [![Partial edge contact](assets/readme/tacsense-boundary-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-boundary-contact.mp4) | [![Partial corner contact](assets/readme/tacsense-corner-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-corner-contact.mp4) | [![Dynamic multi-contact](assets/readme/tacsense-multi-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-multi-contact.mp4) |

## V5 release contents

V5 ships four pretrained encoders and their full model tensor states in the GitHub checkout, alongside the model definitions and MuJoCo collection tool. The full training data are distributed separately.

| Section | Contents |
|---|---|
| [main](main/README.md) | Model installation, inference, training and archived model states |
| [dataset](dataset/README.md) | Labeled simulation data, covering all 30 protocols in train and 25 in validation |
| [collection](collection/README.md) | Standalone MuJoCo scene with three starter presets: load–release, translation and rotation |

The [source repository](https://github.com/Drgon-li/TacSense) uses `main` for the integrated package. The `dataset` and `collection` branches provide standalone views. See the [release notes](RELEASE.md) for download availability.

## Models

| Model ID | Architecture | Encoder parameters |
|---|---|---:|
| `cnn_lstm_small` | CNN-LSTM Small | 365,632 |
| `cnn_lstm_large` | CNN-LSTM Large | 1,356,240 |
| `tacsense_small` | TacSense Dual Tiny | 356,608 |
| `tacsense_large` | TacSense Dual Base | 1,360,000 |

All four models share the `[B,25,96] → [B,128]` interface. Each input contains 25 frames of normal force in newtons at 30 Hz for one 96-taxel array, with a validity mask of the same shape. Pretrained encoders use the bundled training-set normalization. See the [model guide](main/README.md) for random initialization and pretrained inference.

## Quick start from a GitHub clone

The checkout includes [one small MuJoCo episode](examples/load-release.h5) and the normalization file. The following demo runs a randomly initialized encoder and prints a finite `[1,128]` token.

```bash
python -m pip install './main[model,data]'
tacsense-encode --model tacsense_small --random-init --seed 42 \
  --normalizer dataset/data/normalization.json --episode examples/load-release.h5 --anchor 120
```

For your own episode, install `./main` and `./collection` and run `tacsense-collect --preset load-release --output example.h5`. For pretrained inference and training, see the [model guide](main/README.md#original-models-and-pretrained-weights) and [dataset card](dataset/README.md).

## Citation

If you use TacSense in your research, please cite the [CableVLA paper](https://arxiv.org/abs/2609.25606).

```bibtex
@misc{teng2026cablevla,
  author        = {Zhifei Teng and Bo Feng and Xiang Zou and Jinpeng Xiao
                   and Min Li and Zhouping Yin and Yiqun Li},
  title         = {{CableVLA}: Simulation-Privileged Global--Local
                   Representation Learning for Cable Routing},
  year          = {2026},
  eprint        = {2609.25606},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2609.25606}
}
```

## Licenses

| Asset | License or status |
|---|---|
| Project-owned code, collector, and procedural scenes | [Apache-2.0](LICENSE) |
| Simulation dataset, labels, and bundled episode | CC BY 4.0 ([dataset](dataset/LICENSE), [demo](examples/LICENSE)) |
| Pretrained encoders and full archived model tensors | [CC BY 4.0](main/weights/LICENSE) |
| Paper figures and video assets | Documentation display ([copyright and attribution notice](assets/readme/NOTICE)) |
