import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gensim.models import KeyedVectors
import gensim.downloader as api
from sklearn.manifold import TSNE

# ---------------------------------------------------------
# 1. 加载两个不同的预训练模型 [cite: 8, 33]
# ---------------------------------------------------------
print("正在加载 GloVe 模型 (本地文件)...")
# 加载你下载好的 GloVe 文件 [cite: 30, 33]
glove_path = 'glove.6B.100d.txt'
model_glove = KeyedVectors.load_word2vec_format(glove_path, binary=False, no_header=True)

print("正在加载 Word2Vec 模型 (在线下载轻量版)...")
# 自动下载经过缩减的 word2vec 模型用于对比
model_w2v = api.load("glove-wiki-gigaword-50") 

# ---------------------------------------------------------
# 2. 相似度对比与模型差异分析 [cite: 44, 45]
# ---------------------------------------------------------
print("\n--- 任务 1: 相似度对比表格 ---")
test_pairs = [
    ('king', 'queen'), 
    ('paris', 'france'), 
    ('apple', 'banana'), 
    ('dog', 'cat'), 
    ('computer', 'keyboard')
]

results = []
for w1, w2 in test_pairs:
    sim_glove = model_glove.similarity(w1, w2)
    sim_w2v = model_w2v.similarity(w1, w2)
    results.append({
        "词语对": f"{w1} - {w2}",
        "GloVe 相似度": f"{sim_glove:.4f}",
        "Word2Vec 相似度": f"{sim_w2v:.4f}"
    })

# 使用 Pandas 输出对比表格 
df = pd.DataFrame(results)
print(df.to_string(index=False))

# ---------------------------------------------------------
# 3. 语义类比任务结果 [cite: 13, 35, 46]
# ---------------------------------------------------------
print("\n--- 任务 2: 语义类比推理结果 ---")
# 语义类比公式: vec(c) + vec(b) - vec(a) [cite: 13, 36]
analogies = [
    ('man', 'woman', 'king'),   # man:woman :: king:?
    ('france', 'paris', 'italy'), # france:paris :: italy:?
    ('tall', 'taller', 'short')   # tall:taller :: short:?
]

for a, b, c in analogies:
    # 使用 most_similar 执行运算 [cite: 37]
    res = model_glove.most_similar(positive=[c, b], negative=[a], topn=1)[0]
    print(f"类比推理: {a} -> {b} 相当于 {c} -> {res[0]} (置信度: {res[1]:.4f})")

# ---------------------------------------------------------
# 4. 可视化图表 (t-SNE) [cite: 6, 14, 38, 47]
# ---------------------------------------------------------
print("\n--- 任务 3: 生成可视化图表 ---")
# 解决 Mac 中文显示乱码 [cite: 42]
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"] 
plt.rcParams["axes.unicode_minus"] = False 

# 准备测试词汇 [cite: 39]
words = ["king", "queen", "man", "woman", "apple", "banana", "orange", "car", "bus", "bike", "river", "sea"]
vectors = np.array([model_glove[w] for w in words])

# t-SNE 降维 [cite: 14, 40]
# perplexity 必须小于样本数 [cite: 40, 41]
tsne = TSNE(n_components=2, perplexity=len(words)-1, random_state=42, init='pca')
data_2d = tsne.fit_transform(vectors)

plt.figure(figsize=(12, 8))
plt.scatter(data_2d[:, 0], data_2d[:, 1], c='red', edgecolors='k')

# 标注词语名称 
for i, word in enumerate(words):
    plt.annotate(word, (data_2d[i, 0], data_2d[i, 1]), textcoords="offset points", xytext=(0,10), ha='center')

plt.title("词向量语义分布 t-SNE 聚类图")
plt.savefig('word_vectors_cluster.png') # 保存图表 
print("图表已成功保存为 'word_vectors_cluster.png'")
plt.show()