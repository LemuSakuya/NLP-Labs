# NLP-Labs

自然语言处理课程实验代码合集，包含文本分析、词向量、情感分类和命名实体识别实验。

## 实验内容

### Lab 1 — Stanza 多任务文本分析 (`lab1.py`)

基于 [Stanza](https://stanfordnlp.github.io/stanza/) 对中英文文本进行端到端的语言学分析，覆盖以下任务：

- 分词与分句
- 词性标注 (POS)
- 词形还原 (Lemma)
- 依存句法分析 (depparse)
- 成分句法分析 (constituency)
- 命名实体识别 (NER)
- 情感分析 (sentiment)
- 语言检测 (langid)
- 词频统计

> 首次运行前需要执行 `test.py` 下载英文与简体中文模型。

### Lab 2 — 词向量相似度与可视化 (`lab2.py`)

基于 [gensim](https://radimrehurek.com/gensim/) 的词向量实验，包含：

- 加载本地 GloVe (`glove.6B.100d.txt`) 与在线轻量 Word2Vec (`glove-wiki-gigaword-50`) 两个模型
- 词对相似度对比表格
- 语义类比推理（如 `king - man + woman ≈ queen`）
- 使用 t-SNE 对词向量进行 2D 可视化，输出 `word_vectors_cluster.png`

### Lab 3 — 文本情感分析与文本分类 (`lab3.py`)

基于 `uer/roberta-base-finetuned-jd-binary-chinese` 模型进行中文文本正面/负面情感预测：

- 使用 `Dataset` 和 `DataLoader` 批量处理文本
- 输出预测标签、置信度和正负面概率分布
- 预测结果保存至 `lab3_sentiment_results.txt`
- draw.io Mermaid 流程图位于 `lab3_mermaid.md`

### Lab 4 — 序列标注与命名实体识别 (`lab4.py`)

在 CoNLL-2003 数据集上对比规则方法、CRF 和 BERT 三种 NER 方法：

- 识别人名、组织名、地名和其他专有实体
- 使用统一的实体级严格匹配 Precision、Recall 和 F1 进行评价
- 实验结果保存至 `lab4_ner_comparison.txt` 和 `lab4_ner_metrics.csv`
- draw.io Mermaid 流程图位于 `lab4_mermaid.md`
- 使用 `generate_lab4_report.py` 生成 Word 实验报告

## 环境依赖

建议使用 Python 3.10 或更高版本，并在虚拟环境中安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

主要依赖：

| 用途 | 依赖 |
|---|---|
| 基础数据处理与可视化 | `numpy`、`pandas`、`matplotlib`、`scikit-learn` |
| 文本分析与词向量 | `stanza`、`gensim` |
| 预训练模型 | `torch`、`transformers`、`datasets` |
| NER 与序列标注 | `sklearn-crfsuite`、`seqeval` |
| Word 实验报告生成 | `python-docx` |

## 运行

```bash
# 首次使用 Stanza 前下载模型
python test.py

# Lab 1: Stanza 文本分析
python lab1.py

# Lab 2: 词向量分析（需要先在项目根目录放好 glove.6B.100d.txt）
python lab2.py

# Lab 3: 中文文本情感分析
python lab3.py

# Lab 4: 三种命名实体识别方法对比
python lab4.py

# 生成 Lab 4 实验报告
python generate_lab4_report.py
```

Lab 4 支持通过参数调整实验规模：

```bash
python lab4.py --train-size 3000 --test-size 500 --bert-test-size 200
python lab4.py --help
```

## 输出文件

| 文件 | 说明 |
|---|---|
| `lab3_sentiment_results.txt` | 实验三情感预测结果 |
| `lab3_mermaid.md` | 实验三 draw.io Mermaid 流程图 |
| `lab4_ner_comparison.txt` | 实验四 NER 对比结果与实体示例 |
| `lab4_ner_metrics.csv` | 实验四 Precision、Recall 和 F1 指标 |
| `lab4_mermaid.md` | 实验四 draw.io Mermaid 流程图 |
| `实验四_序列标注与命名实体识别_实验报告.docx` | 实验四完整实验报告 |

Mermaid 流程图可在 draw.io 中通过 **调整图形 → 插入 → 高级 → Mermaid** 导入。

## 模型与资源文件

由于体积原因，以下文件未提交到仓库，请自行准备：

- `glove.6B.100d.txt` (~347 MB) — 从 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) 下载 `glove.6B.zip` 后解压获得

首次运行实验三和实验四时，Hugging Face 会自动下载并缓存所需的数据集与预训练模型。
