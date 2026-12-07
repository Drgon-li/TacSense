---
library_name: pytorch
license: cc-by-4.0
tags:
- robotics
- tactile
- feature-extraction
---

# TacSense V5 model card

This bundle contains two CNN-LSTM and two dual-branch TacSense tactile encoders. They use 25 frames of 96-array normal-force readings at 30 Hz and return one 128-D representation per array. Inference uses only tactile values and observation-validity masks.

The four model directories bind encoder weight hashes, the frozen normalizer and the V4.1 source checkpoint hash. The source models were trained with A–D task supervision and E1/E3 auxiliaries on simulation data. Full original model tensor states are separately packaged in `original_checkpoints/`.

The corrected V4.1 public-validation formal-head binary macro-AUPRC was 0.5773 (CNN-LSTM Small), 0.5984 (CNN-LSTM Large), 0.6184 (Dual Tiny), and 0.6521 (Dual Base). These are formal head scores, not measurements of hardware transfer or deployment success. Published encoder outputs need application-specific readouts for tactile predictions. Real hardware requires verified channel ordering and signal compatibility.

The [source repository](https://github.com/Drgon-li/TacSense) includes these weights. See the [encoder guide](../README.md) for installation and usage. The pretrained weights and full original model tensor states are licensed under [CC BY 4.0](LICENSE). Please credit the TacSense contributors, link to the license, and indicate any changes when sharing the weights.
