# TacSense V5

[English](README.md) · [CableVLA 论文主页](https://drgon-li.github.io/CableVLA/) · [Hugging Face 数据集](https://huggingface.co/datasets/flyingTeng/TacSense_Dataset)

TacSense 是 [CableVLA](https://drgon-li.github.io/CableVLA/) 中用于表征局部接触动态的触觉编码器。它的双分支设计让同一个表征兼顾两个问题：**接触斑在阵列上是什么形状，以及它随时间怎样变化**。整帧分支把每张法向力图编码成一个帧特征，并按时间建模整体受力与接触斑的演化。Taxel 分支先建模每个触觉单元的局部响应，再结合单元位置做空间交互，让表示保留接触斑的位置、形状和局部变化。两支融合后，将 96 个触觉单元在 30 Hz 下采集的 25 帧法向力压缩为每阵列一个 128 维向量。训练时，仿真接触状态、事件和辅助触觉目标提供监督；推理时只需触觉历史与观测有效掩码。

![TacSense 方法图：整帧与逐 taxel 双分支、融合和训练监督](assets/readme/tacsense-architecture.png)

*CableVLA 图 3。右侧的双阵列接口展示了同一 encoder 在论文策略中的使用方式。*

## 模型对比

![TacSense 与 CNN-LSTM、TCN、Temporal Transformer 的能力雷达图](assets/readme/tacsense-capability-radar.webp)

*CableVLA 图 5。五种模型在六类触觉能力上的对比，依次为联合训练任务头、冻结 Linear Probe 和冻结 MLP2 Probe。每种协议单独归一化。*

V4.1 公开验证集原始指标：[联合训练任务头](assets/readme/radar-formal-raw.png) · [Frozen Linear](assets/readme/radar-linear-raw.png) · [Frozen MLP2](assets/readme/radar-mlp2-raw.png)。

## 仿真采集视频

这些片段来自正式仿真采集。正式采集注册了 D00–D29 共 30 类协议，还包括滑移转换、滚动、接触丢失与恢复、多点载荷转移等工况。点击缩略图可播放论文主页上的原视频。

| 法向加载与卸载 | 平移与旋转 | 接触丢失与重接触 |
| :---: | :---: | :---: |
| [![法向加载与卸载](assets/readme/tacsense-normal-loading.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-normal-loading.mp4) | [![平移与旋转](assets/readme/tacsense-translation-rotation.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-translation-rotation.mp4) | [![接触丢失与重接触](assets/readme/tacsense-loss-recontact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-loss-recontact.mp4) |

| 边缘部分接触 | 角部部分接触 | 动态多点接触 |
| :---: | :---: | :---: |
| [![边缘部分接触](assets/readme/tacsense-boundary-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-boundary-contact.mp4) | [![角部部分接触](assets/readme/tacsense-corner-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-corner-contact.mp4) | [![动态多点接触](assets/readme/tacsense-multi-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-multi-contact.mp4) |

## V5 开源包

V5 的 GitHub 仓库随附四档预训练编码器、完整模型张量、原始架构、训练入口与 MuJoCo 采集工具。完整训练数据单独分发。

| 板块 | 内容 |
|---|---|
| [main](main/README.md) | 模型定义、推理、从头训练与微调，以及完整 V4.1 模型张量 |
| [dataset](dataset/README.md) | 带标签的正式仿真数据，共 3,865 个 episode、1,166,919 个窗口。训练集覆盖 30 类协议，验证集覆盖 25 类 |
| [collection](collection/README.md) | 独立 MuJoCo 采集工具，首版提供加载–释放、横向移动、旋转三个入门预设 |

[开源仓库](https://github.com/Drgon-li/TacSense)的 `main` 分支包含完整代码，`dataset` 和 `collection` 分支可单独浏览各自板块。数据和权重的下载状态见[发布说明](RELEASE.md)。

## 模型

| 模型 ID | 对应架构 | Encoder 参数量 |
|---|---|---:|
| `cnn_lstm_small` | CNN-LSTM Small | 365,632 |
| `cnn_lstm_large` | CNN-LSTM Large | 1,356,240 |
| `tacsense_small` | TacSense Dual Tiny | 356,608 |
| `tacsense_large` | TacSense Dual Base | 1,360,000 |

四档模型共用 `[B,25,96] → [B,128]` 接口。每个输入对应一个 96-taxel 阵列的 25 帧、30 Hz 法向力序列，单位为牛顿，并附有同形的有效性掩码。预训练模型会应用配套的训练集归一化。随机初始化和预训练推理用法见[模型与训练说明](main/README.md)。

## 快速开始

从 GitHub 克隆后，在仓库根目录运行以下命令。仓库随附[一条小型 MuJoCo 触觉轨迹](examples/load-release.h5)和归一化文件，演示用随机初始化的模型输出一个有限的 `[1,128]` 向量。

```bash
python -m pip install './main[model,data]'
tacsense-encode --model tacsense_small --random-init --seed 42 \
  --normalizer dataset/data/normalization.json --episode examples/load-release.h5 --anchor 120
```

如需自行采集，安装 `./main` 和 `./collection` 后运行 `tacsense-collect --preset load-release --output example.h5`。使用预训练模型或训练时，请参阅[模型使用说明](main/README.md#original-models-and-pretrained-weights)和[数据卡](dataset/README.md)。

## 论文引用

如果在研究中使用 TacSense，请引用 [CableVLA 论文](https://arxiv.org/abs/2609.25606)。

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

## 许可证

| 资产 | 许可证或状态 |
|---|---|
| 项目自有代码、采集器及程序化场景 | [Apache-2.0](LICENSE) |
| 仿真数据集、标签及仓库演示轨迹 | CC BY 4.0（[数据集](dataset/LICENSE)、[演示样例](examples/LICENSE)） |
| 预训练编码器和完整归档模型张量 | [CC BY 4.0](main/weights/LICENSE) |
| 论文图和视频素材 | 用于项目文档展示（[版权与署名说明](assets/readme/NOTICE)） |
