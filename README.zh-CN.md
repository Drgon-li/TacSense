# TacSense V5

[English](README.md) · [CableVLA 论文主页](https://drgon-li.github.io/CableVLA/)

TacSense 是 [CableVLA](https://drgon-li.github.io/CableVLA/) 中用于表征局部接触动态的触觉编码器。它的双分支设计让同一个表征兼顾两个问题：**接触斑在阵列上是什么形状，以及它随时间怎样变化**。整帧分支把每张法向力图编码成一个帧特征，并按时间建模整体受力与接触斑的演化。Taxel 分支先建模每个触觉单元的局部响应，再结合单元位置做空间交互，让表示保留接触斑的位置、形状和局部变化。两支融合后，将 96 个触觉单元在 30 Hz 下采集的 25 帧法向力压缩为每阵列一个 128 维向量。训练时，仿真接触状态、事件和辅助触觉目标提供监督；推理时只需触觉历史与观测有效掩码。

![TacSense 方法图：整帧与逐 taxel 双分支、融合和训练监督](assets/readme/tacsense-architecture.png)

*CableVLA 图 3。右侧的双阵列接口展示了同一 encoder 在论文策略中的使用方式。*

## 模型对比

![TacSense 与 CNN-LSTM、TCN、Temporal Transformer 的能力雷达图](assets/readme/tacsense-capability-radar.webp)

*CableVLA 图 5。五种模型在六类触觉能力上的对比，依次为联合训练任务头、冻结 Linear Probe 和冻结 MLP2 Probe。每种协议单独归一化。*

V4.1 公开验证集原始指标：[联合训练任务头](assets/readme/radar-formal-raw.png) · [Frozen Linear](assets/readme/radar-linear-raw.png) · [Frozen MLP2](assets/readme/radar-mlp2-raw.png)。

## 仿真采集视频

这些示例使用受控物体与触觉阵列接触，展示接触斑随受力、运动和接触条件的变化。点击缩略图播放论文主页上的原视频。

| 法向加载与卸载 | 平移与旋转 | 接触丢失与重接触 |
| :---: | :---: | :---: |
| [![法向加载与卸载](assets/readme/tacsense-normal-loading.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-normal-loading.mp4) | [![平移与旋转](assets/readme/tacsense-translation-rotation.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-translation-rotation.mp4) | [![接触丢失与重接触](assets/readme/tacsense-loss-recontact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-loss-recontact.mp4) |

| 边缘部分接触 | 角部部分接触 | 动态多点接触 |
| :---: | :---: | :---: |
| [![边缘部分接触](assets/readme/tacsense-boundary-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-boundary-contact.mp4) | [![角部部分接触](assets/readme/tacsense-corner-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-corner-contact.mp4) | [![动态多点接触](assets/readme/tacsense-multi-contact.jpg)](https://drgon-li.github.io/CableVLA/videos/tacsense-multi-contact.mp4) |

## V5 开源包

V5 提供四档预训练模型、原始架构与训练入口、仿真数据集和 MuJoCo 采集工具。

| 板块 | 内容 |
|---|---|
| [main](main/README.md) | 模型定义、推理、从头训练与微调，以及完整 V4.1 模型张量 |
| [dataset](dataset/README.md) | 仿真训练集和验证集，共 3,865 个 episode、1,166,919 个窗口 |
| [collection](collection/README.md) | 独立 MuJoCo 触觉仿真，支持加载–释放、横向移动和旋转采集 |

`main` 分支包含完整代码，`dataset` 和 `collection` 分支可单独浏览各自板块。数据和模型权重已在本地整理，计划分别通过 Hugging Face Dataset 和 Model 仓库分发。

## 模型

| 模型 ID | 对应架构 | Encoder 参数量 |
|---|---|---:|
| `cnn_lstm_small` | CNN-LSTM Small | 365,632 |
| `cnn_lstm_large` | CNN-LSTM Large | 1,356,240 |
| `tacsense_small` | TacSense Dual Tiny | 356,608 |
| `tacsense_large` | TacSense Dual Base | 1,360,000 |

四档模型共用 `[B,25,96] → [B,128]` 接口。输入为以牛顿计的法向力与同形的有效性掩码，预训练模型会应用配套的训练集归一化。模型可随机初始化或加载预训练权重，具体用法见[模型与训练说明](main/README.md)。

## 快速开始

在包含已准备权重的 V5 工作区根目录运行以下命令，采集一条轨迹并生成一个触觉向量。

```bash
python -m pip install './main[model,data]' ./collection
tacsense-collect --preset load-release --output example.h5
tacsense-encode --model tacsense_large --model-dir main/weights/encoders --episode example.h5 --anchor 120
```

当前为本地发布候选版。公开发布需完成代码、模型权重、数据和仿真资产的授权确认。详见[发布说明](RELEASE.md)。
