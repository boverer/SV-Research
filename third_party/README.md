# 第三方依赖

## 3D-Speaker

| 项目 | 记录 |
|---|---|
| 上游 | [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) |
| 固定版本 | `065629c313eaf1a01c65c640c46d77e61e9607b4`，来自现有本地 HEAD |
| 上游许可 | Apache License 2.0，接入时保留上游 LICENSE 和适用的版权、NOTICE、第三方声明 |
| 源码位置 | `third_party/3D-Speaker/` |
| 当前状态 | 已从本地 Git 对象按固定 commit 导出必要的官方文件，保持上游相对路径及文件内容 |

当前树用于运行普通 SV，可逐文件对比上游 commit。源码保留 Apache 2.0 原文和原有文件头。项目级适配全部位于 model/。后续若改为 submodule，先确认上游固定版本可取得，再用相同的模型、预处理和评分测试复验。

普通 SV 首期关注 `speakerlab/dataset/dataset.py`，`speakerlab/process/processor.py` 中的 WavReader、FBank、SpkVeriAug，及 `augmentation.py`，ERes2Net、ECAPA-TDNN，以及 `speakerlab/bin/` 的训练、提取、评分入口和 `speakerlab/utils/` 配套组件。

现有 `E:\3D-Speaker` 本地检出通过 Git 对象连通性检查。其暂存区有经确认的 217 项有意精简删除，另有 `speakerlab/bin/infer_sv.py` 工作区修改。工作区中的音频解码变化应先做复现对照，再决定是否纳入项目 Model 适配。本次导出使用 Git 基线文件，未包含本地推理改动，也未拷贝被精简的无关任务。官方配方 YAML 保留作对照，项目实际配置位于 model/configs。
