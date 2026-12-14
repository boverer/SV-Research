# SV Research

面向声纹验证（Speaker Verification）的研发工程。项目用于统一处理多来源数据、复用训练与评估的数据接口，并按可复现的实验配置比较模型。

## 目录

| 路径 | 职责 |
|---|---|
| `dataset/` | 将原始索引适配为统一 Manifest，校验数据，统计元数据并构建 Trial。 |
| `model/` | 维护统一 Speaker Dataset、标签映射、模型、损失、训练、推理和评估。 |
| `third_party/` | 记录上游依赖来源、固定版本及项目适配边界。 |
| `docs/` | 项目级设计、迁移记录与复现文档。 |
| `tests/` | 数据契约、跨模块集成和小规模冒烟测试。 |
| `configs/` | 项目级数据根、运行路径和共享配置。 |
| `scripts/` | 跨 Dataset 和 Model 的工作流入口。 |

## 数据与模型接口

以九列 CSV Manifest 和 Trial 文件连接数据准备与模型运行。配置提供 Manifest 路径、音频根和实验输出目录。训练从 train split 构建标签映射，评估按 utt_id 关联 Trial 和 embedding。标签映射及运行配置随模型实验保留，原始数据与大型模型产物保存在本地或受控存储。

- [Dataset 目录与 Manifest 契约](dataset/README.md)
- [Model 目录与训练评估职责](model/README.md)
- [官方 3D-Speaker 依赖来源与版本](third_party/README.md)

## 当前阶段

工程骨架和职责说明已建立。下一阶段再接入数据适配器、统一 Dataset、正式配置与第三方源码，并补齐可运行的训练、推理及评估命令。空目录目前用于标明职责，后续纳入 Git 时随实际文件跟踪。
