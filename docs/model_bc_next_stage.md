# 下一阶段：文字基准与预训练语言模型

## 当前进度

2026-12-17：按照模型 A 的同一批外层测试折和 20 个固定支持词种子，完成假名字符 TF-IDF 加 Ridge 的对照实验。主要输入使用 `reading_kana`，以减少普通词多为汉字、拟声拟态词全为假名带来的书写形式混杂。它是**文字基准**，不是预训练语言模型 B。

按候选词族先平均种子，再平均词及六项感官绝对误差，得到暂定整体 MAE：

| 模型 | 0 | 16 | 32 |
|---|---:|---:|---:|
| 平均值基准 | 0.7436 | 0.7421 | 0.7408 |
| 模型 A：12 个音韵特征 Ridge | 0.7478 | 0.7476 | 0.7435 |
| 假名字符 TF-IDF Ridge | 0.7466 | 0.7431 | 0.7413 |

字符基准相对平均值的 MAE 差值分别是 +0.0030、+0.0010、+0.0005；成对词族符号翻转检验的 p 值约为 0.42、0.72、0.88。正值表示字符基准误差略高。这些差异很小，置信区间跨过零。不能据此断言字符特征有稳定增益，也不能断言日语音形与感官联想无关。

逐词预测、每次运行指标和配对比较保存在 `results/model_bc_char_reading_kana_*.csv`。

## 模型 B 与模型 C 的预先确定方案

- **B：**日语预训练 BERT 的冻结词表示作为输入，分别训练六个 Ridge 预测头。预训练模型仅用于提取表示；这项实验并不微调 BERT。
- **C：**同一冻结词表示加模型 A 的 12 个音韵特征，仍分别训练六个 Ridge 预测头。
- **主输入：**所有词的假名读音 `reading_kana`。普通词原写法与拟声拟态词写法差异太大，若直接用 `word_japanese`，结果可能反映汉字/假名差异。原写法可作为后续敏感性分析。
- **冻结编码器：**`tohoku-nlp/bert-base-japanese-char-v2`，对非特殊 token 的末层向量取平均。模型卡：[Hugging Face](https://huggingface.co/tohoku-nlp/bert-base-japanese-char-v2)。
- **评价：**严格复用模型 A 的 `model_a_support_samples.csv`、三折测试、20 个种子及 0／16／32 条件。报告整体及分维度 MAE，比较时先在词上平均种子，再在词族上聚合。模型 B、C 与平均值、A 和字符基准比较。
- **解释边界：**0 样本意味着没有使用本数据集中拟声拟态词的感官评分；预训练 BERT 在预训练语料中可能见过某些词，不能称为“模型从未见过拟声拟态词”。

## 运行

在项目根目录，先创建环境并安装依赖（实验室电脑或 Colab 均可）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-bert.txt
```

先做只运行两个种子的代码检查：

```bash
.venv/bin/python scripts/run_text_models.py --encoder bert --quick
```

然后运行完整 20 种子实验，并自动使用 CUDA、MPS 或 CPU：

```bash
.venv/bin/python scripts/run_text_models.py --encoder bert
.venv/bin/python scripts/compare_text_models.py --predictions results/model_bc_bert_reading_kana_predictions.csv
```

如果实验室的 NVIDIA 显存不足，可加 `--device cpu --batch-size 8`；冻结模型只在提取 504 个词的表示时使用深度学习框架，之后的 Ridge 训练在 CPU 上运行。缓存位于未提交的 `data/derived/`。

当前本机无法连接 PyPI，也没有安装 PyTorch、Transformers 或模型权重，因此 **B、C 尚未运行**。安装或运行失败时，先保留报错信息，不要把字符基准冒充 BERT 结果。

## 词族与数据定稿

108 个拟声拟态词的人工词族审查表仍全部显示 Pending。先检查 `data/review/ideophone_family_review.xlsx`，再看 `data/review/cross_family_similarity_candidates.csv` 中的跨候选词族近似词，例如“ぴったり／ぴたり”。字符相似并不自动代表同一词族。确认后写回主表的 `family_id`、`family_review_status` 和最终折号，**重跑 A、字符基准、B、C 全部模型**，以便正式论文使用同一最终划分。
