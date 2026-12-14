# Dataset

负责原始数据适配、Manifest 生成、完整性检查、预处理、统计和 Trial 构建。原始音频及下载包的存放位置由配置提供。

| 目录 | 职责 |
|---|---|
| `adapters/` | 解析各数据集原始元数据，映射为统一字段。 |
| `scripts/` | 下载、解包、预处理、检查、统计及生成 Trial 的入口。 |
| `schema/` | 保存 Manifest、Trial 的格式定义和样例。 |

统一 Manifest 字段依次为：

```text
dataset_id,split,utt_id,audio_path,speaker_id,segment_id,device,distance,dialect
```

`audio_path` 相对于配置中的音频根目录。以 `(dataset_id, utt_id)` 唯一定位输入样本，以 `(dataset_id, speaker_id)` 表达说话人身份。Trial 端点使用与 Model 评估一致的样本 ID。segment、设备、距离和方言用于协议构建及统计。

- [Manifest 规范](schema/manifest.md)
- [官方 Trial 与 General Trial 协议](schema/trial.md)
