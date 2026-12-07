# TacSense V5

[简体中文](README.zh-CN.md) · [CableVLA Paper Project Page](https://drgon-li.github.io/CableVLA/)

TacSense is the tactile encoder in [CableVLA](https://drgon-li.github.io/CableVLA/). Its two branches capture complementary aspects of local contact: **the geometry of the contact patch and how it evolves over time**. The frame branch embeds each force map and tracks how the whole-array contact pattern evolves. The taxel branch models each taxel's temporal response before exchanging information across taxel positions, capturing contact location, shape and local changes. The two branches fuse 25 frames of normal force at 30 Hz from a 96-taxel array into one 128-dimensional token per array. Simulated contact states, events and auxiliary tactile targets provide training supervision. Inference uses tactile history and its observation-validity mask.

![TacSense architecture showing the whole-frame and taxel branches, fusion and training objectives](assets/readme/tacsense-architecture.png)

*CableVLA Fig. 3. The multi-array panel shows how the policy uses a shared encoder for two tactile arrays.*

## Comparison with other encoders

![Capability radar comparing TacSense with CNN-LSTM, TCN and Temporal Transformer](assets/readme/tacsense-capability-radar.webp)

*CableVLA Fig. 5. Five models are compared across six tactile capability families under jointly trained heads, a frozen linear probe and a frozen MLP2 probe. Scores are normalized separately for each protocol.*

Original metrics on V4.1 public validation: [Jointly trained heads](assets/readme/radar-formal-raw.png) · [Frozen Linear](assets/readme/radar-linear-raw.png) · [Frozen MLP2](assets/readme/radar-mlp2-raw.png).

## Simulation collection videos

These clips show how controlled probes change the tactile contact patch through loading, motion and different contact conditions. Click a thumbnail to open the original video on the project page.

| Normal loading and unloading | Translation and rotation | Contact loss and recontact |
| :---: | :---: | :---: |
| [![Normal loading and unloading](assets/readme/tacsense-normal-loading.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-normal-loading.mp4) | [![Translation and rotation](assets/readme/tacsense-translation-rotation.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-translation-rotation.mp4) | [![Contact loss and recontact](assets/readme/tacsense-loss-recontact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-loss-recontact.mp4) |

| Partial edge contact | Partial corner contact | Dynamic multi-contact |
| :---: | :---: | :---: |
| [![Partial edge contact](assets/readme/tacsense-boundary-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-boundary-contact.mp4) | [![Partial corner contact](assets/readme/tacsense-corner-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-corner-contact.mp4) | [![Dynamic multi-contact](assets/readme/tacsense-multi-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-multi-contact.mp4) |

## V5 release contents

V5 provides four pretrained encoders, original model definitions, simulation data and a MuJoCo collection tool.

| Section | Contents |
|---|---|
| [main](main/README.md) | Model installation, inference, training and archived model states |
| [dataset](dataset/README.md) | Simulation train and validation dataset, index and data contract |
| [collection](collection/README.md) | Standalone sensor-centric MuJoCo scene and collection presets |

The source checkout uses `main` for the integrated package. The `dataset` and `collection` branches provide standalone views. Large files in the local release candidate are staged for their respective Hugging Face repositories.

Quick start from this workspace:

```bash
python -m pip install './main[model,data]' ./collection
tacsense-collect --preset load-release --output example.h5
tacsense-encode --model tacsense_large --model-dir main/weights/encoders --episode example.h5 --anchor 120
```

This is a release candidate. Public distribution requires approval of the code, weights, dataset and scene assets, followed by addition of the approved licenses and published repository references. See [release readiness](RELEASE.md).
