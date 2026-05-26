# NLP-Labs

自然语言处理课程实验代码合集。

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

## 环境依赖

```bash
pip install -r requirements.txt
```

主要依赖：`stanza`、`gensim`、`numpy`、`pandas`、`matplotlib`、`scikit-learn`。

## 运行

```bash
# 首次使用 Stanza 前下载模型
python test.py

# Lab 1: Stanza 文本分析
python lab1.py

# Lab 2: 词向量分析（需要先在项目根目录放好 glove.6B.100d.txt）
python lab2.py
```

## 资源文件说明

由于体积原因，以下文件未提交到仓库，请自行准备：

- `glove.6B.100d.txt` (~347 MB) — 从 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) 下载 `glove.6B.zip` 后解压获得
