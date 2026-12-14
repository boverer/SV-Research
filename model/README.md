# Model

负责通用数据加载、模型开发、训练、推理、验证及实验比较。从配置读取 Dataset 产出的 Manifest、音频根和 Trial 路径。

| 目录 | 职责 |
|---|---|
| `datasets/` | 统一 Speaker Dataset、训练标签映射、特征读取与批处理。 |
| `models/` | 声纹模型构造和上游模型的项目适配。 |
| `losses/` | 损失、分类头和相关训练配置。 |
| `training/` | 训练循环、优化器、调度器及 checkpoint 保存与恢复。 |
| `evaluation/` | 提取 embedding、计算 Trial 分数、EER、minDCF 及性能基准。 |
| `configs/` | 模型、训练和评估配方。 |
| `scripts/` | 模型训练、推理、导出和评估入口。 |
| `experiments/` | 本地运行目录，存放解析配置、日志、checkpoint 和模型评估结果。 |

训练标签映射由正式训练 split 构建并随实验保存。评估以样本 ID 对齐 Trial 和 embedding，推理前端配置随实验记录。原始音频准备和 Trial 构建由 Dataset 侧负责。

## ERes2Net 入口

从项目根运行以下命令。配置内的相对路径以声明路径的 YAML 文件为基准。

    conda run -n kws python -B -m model.datasets.test_speaker_dataset --config model/configs/development.yaml
    python -B -m model.scripts.train_eres2net --config model/configs/train.example.yaml
    python -B -m model.scripts.evaluate_eres2net --config model/configs/evaluation.example.yaml --stage all

第一条是单批 CPU 开发验证，权重、标签与结果归入 experiments/development_only。正式入口要求 train split、正式标签映射、真实训练数据和 CUDA；多 GPU 使用 torchrun，并依赖 NCCL。默认正式配方的速度扰动另需具备 SoX effects 的 torchaudio，增强需配置 MUSAN/RIRS 索引。现有 kws 适用于开发验证。

训练调用官方 epoch 循环，使用官方 ERes2Net、CosineClassifier、ArcMarginLoss、SGD 与学习率/边距调度。配置快照、训练 Manifest SHA-256 与 speaker mapping 保存在 run。恢复时使用相同配置并追加 --resume，恢复模型、分类头、优化器及 epoch；随机数状态未保存，恢复不保证训练逐步完全相同。

评估按 Trial 提取所需的全句向量，使用原始 utt_id 保存 ARK/SCP。--stage extract 仅提取，--stage score 从 evaluation.embedding_dir 的 ARK 评分，--stage all 执行两者。评分输出逐对 score 和包含 EER 百分数、归一化 minDCF 的 JSON。官方 Trial 和 Dataset 构建的 General Trial 均以独立文件输入。正式评估配置会拒绝已标记为 development_only 的 checkpoint 或 embedding。
