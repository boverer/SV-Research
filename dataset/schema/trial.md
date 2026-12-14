# Trial 格式与协议

## 来源和职责

3D-Speaker 在原始数据中分别提供 Cross-Device、Cross-Distance、Cross-Dialect 的官方 Trial。它们是三个独立协议，保留各自文件、顺序、标签和名称。项目自编的 General Trial 参考官方 Trial 的组织方式，结合源数据中的说话人、片段和设备信息生成，并独立记录协议名称及指标。官方和 General Trial 的交集可用于追溯关系，交集不能替代任一原始协议。

Dataset 根据 Manifest 产出 Trial。Model 对相同端点 ID 提取 Embedding、打分，并计算 EER 和 minDCF。General Trial 构建不需要音频文件、推理路径列表、Embedding 或模型环境。

## General Trial

输入为九列 Manifest，运行显式指定一个 dataset_id 和一个 split，端点沿用此范围内的原始 utt_id。输入 CSV 行顺序和随机种子影响产物，历史种子为 20261211。端点规范为字典序较小的 ID 在前，配对去重。

| 标签 | 片段关系 | 规则 |
|---|---|---|
| target | same | 同人、同一非空 Segment，两端 device 均非空且不同；枚举全部合格对。 |
| target | different | 同人、两个已知且不同的 Segment。按字典序循环选择下一 Segment，为每个符合条件的样本从该组随机抽一端；不是全量枚举。 |
| nontarget | N/A | 异人。先保证每条音频参加负配对，再抽样补到正对数的五倍。若覆盖阶段已经超过目标负对数，保留覆盖结果并报告实际数。 |

缺少 Segment 的样本不参加正配对，缺少 device 的样本仍可参加异段正对。距离和方言仍是 Manifest 元数据，General Trial 没有新增按距离或方言控制的配对条件。来自其他数据集的记录可复用同一逻辑，报告会列出缺失和未覆盖数量。合并多个数据集的评估需要单独定义全局端点编码；本入口限定一个数据集加 split，防止裸 utt_id 在一次运行中发生跨域冲突。若由于元数据不足只产出一种标签，报告标示 has_both_labels 为 false，应保留为覆盖诊断，不用于计算 EER/minDCF。

## 文件格式

- 官方文件为无表头文本，样例为 `utt1 utt2 target`，维持原样使用。
- General Trial TXT 为 UTF-8、LF 换行、无表头，按空格分隔 `utt1 utt2 speaker_label segment_relation`。官方评分器使用前三列。
- General Trial TSV 为 UTF-8 BOM，带表头，列顺序与 TXT 一致。
- trial_statistics.json 记录配对数量、各条件实际和理论容量、缺失、各类音频覆盖和种子。样本 100% 参与只说明至少出现在一个配对中。异段和负对仍是采样结果。

```powershell
python -B E:\SV-Research\dataset\scripts\build_trial.py "E:\path\manifest.csv" --dataset-id 3d_speaker --split test --output-dir "E:\path\new-run"
```

输出目录须事先不存在，以保留既有 Trial。
