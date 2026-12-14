# 统一 Manifest

每个文件是标准逗号分隔 CSV。使用 UTF-8，读取时同时接受带 BOM 的 UTF-8；3D-Speaker 生成入口为兼容现有文件输出 UTF-8 BOM。表头和每条记录均须恰好有九列，表头顺序固定。JSON Schema 描述 CSV 行映射为对象后的约束；表头顺序、跨行唯一性和文件系统约束由 CSV 校验器执行。

```text
dataset_id,split,utt_id,audio_path,speaker_id,segment_id,device,distance,dialect
```

| 字段 | 含义 |
|---|---|
| `dataset_id` | 源数据集命名空间。 |
| `split` | 真实数据划分，例如 train、dev、test，由数据归属显式指定。 |
| `utt_id` | 原始话语或样本 ID。 |
| `audio_path` | 相对配置音频根目录的音频路径。 |
| `speaker_id` | 原始说话人 ID，按字符串保留原值，包括前导零。 |
| `segment_id` | 可选的来源语音片段 ID。 |
| `device` | 可选的采集设备或类别。 |
| `distance` | 可选的录音距离或类别。 |
| `dialect` | 可选的方言标签。 |

前五列必须包含至少一个非空白字符。后四列的列位保留，缺失时写空字符串。身份字段为区分大小写的原始字符串。样本键为 `(dataset_id, split, utt_id)`，在文件和需要合并的 Manifest 集合内保持唯一。不同 split 可以使用同一个 utt_id。说话人与片段统计分别以 `(dataset_id, speaker_id)` 和 `(dataset_id, speaker_id, segment_id)` 去重；片段为空的行不计入片段总数。跨数据集使用 Trial 或 Embedding 时，应维护同一明确的样本命名空间。

写入路径时使用 `/` 分隔，校验兼容输入中的 `\`。拒绝根路径、盘符、UNC、冒号、控制字符以及任何 `..` 路径组件。为兼容 Windows，拒绝保留设备名以及以点或空格结尾的路径组件。通过配置选定音频根后，解析路径与符号链接并验证目标仍位于根目录内。有独立数据根的多数据集应分开做基于文件系统的校验，或统一配置一个实际共享的根目录。未提供 `--audio-root` 时执行路径语法校验；提供根后执行文件系统越界检查，另加 `--check-audio` 则要求每条记录指向存在的文件。
