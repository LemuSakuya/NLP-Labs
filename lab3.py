"""
实验三：文本情感分析与文本分类
基于 BERT 模型对中文文本进行情感极性分析（正面/负面）。
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
import numpy as np

# ---------------------------------------------------------
# 1. 配置参数
# ---------------------------------------------------------
class Config:
    model_name = "uer/roberta-base-finetuned-jd-binary-chinese"
    max_seq_len = 128
    batch_size = 8
    device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()
print(f"使用设备: {cfg.device}")

# ---------------------------------------------------------
# 2. 加载预训练模型和分词器
# ---------------------------------------------------------
print(f"正在加载模型: {cfg.model_name}")
tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name)
model.to(cfg.device)
model.eval()

id2label = model.config.id2label
print(f"标签映射: {id2label}")

# ---------------------------------------------------------
# 3. 定义数据集类
# ---------------------------------------------------------
class SentimentDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }


class DatasetIterater:
    """数据迭代器，从 datas 中提取 input_ids 和 mask"""

    def __init__(self, texts, tokenizer, max_len, batch_size):
        dataset = SentimentDataset(texts, tokenizer, max_len)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def __iter__(self):
        return iter(self.dataloader)


# ---------------------------------------------------------
# 4. 预测函数
# ---------------------------------------------------------
def final_predict(model, data_iter, device):
    """从模型 outputs 中获取预测结果"""
    predictions = []
    probabilities = []
    model.eval()
    with torch.no_grad():
        for batch in data_iter:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            predictions.extend(preds.cpu().numpy().tolist())
            probabilities.extend(probs.cpu().numpy().tolist())
    return predictions, probabilities


# ---------------------------------------------------------
# 5. 主流程
# ---------------------------------------------------------
if __name__ == "__main__":
    test_texts = [
        '#你好2020#新年第一天元气满满的早起出门买早饭结果高估了自己抗冻能力回家成功冻发烧（大概是想告诉我2020要量力而行）然鹅这并不影响后续计划一出门立马生龙活虎新年和新??更配哦??看了误杀吃了大餐就让新的一年一直这样美滋滋下去吧??',
        '大宝又感冒鼻塞咳嗽了，还有发烧。队友加班几天不回。感觉自己的情绪在家已然是随时引爆的状态。情绪一上来，容易对孩子说出自己都想不到的话来……2020年，真的要学会控制情绪，管理好家人健康。这是今年最大的目标。?',
        '还要去输两天液，这天也太容易感冒发烧了，一定要多喝热水啊?',
        '我太难了别人怎么发烧都没事就我一检查甲型流感?',
        '果然是要病一场的喽回来第三天开始感冒今儿还发烧了喉咙眼睛都难受的一匹怎么样能不经意让我的毕设导师看到这条微博并给我放一天假呢?',
    ]

    print("\n正在对测试数据进行情感分析...")
    data_iter = DatasetIterater(test_texts, tokenizer, cfg.max_seq_len, cfg.batch_size)
    preds, probs = final_predict(model, data_iter, cfg.device)

    label_map = {0: "负面", 1: "正面"}
    results = []
    print("\n" + "=" * 70)
    print("情感分析预测结果")
    print("=" * 70)
    for i, (text, pred, prob) in enumerate(zip(test_texts, preds, probs)):
        sentiment = label_map.get(pred, str(pred))
        confidence = max(prob)
        result = (
            f"样本 {i + 1}:\n"
            f"  文本: {text[:80]}...\n"
            f"  情感: {sentiment} (置信度: {confidence:.4f})\n"
            f"  概率分布: 负面={prob[0]:.4f}, 正面={prob[1]:.4f}\n"
        )
        results.append(result)
        print(result)

    # 保存结果到文件
    output_path = "lab3_sentiment_results.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("文本情感分析预测结果\n")
        f.write("=" * 70 + "\n")
        for r in results:
            f.write(r)

    print(f"预测结果已保存到: {output_path}")

    pos_count = sum(1 for p in preds if p == 1)
    neg_count = sum(1 for p in preds if p == 0)
    print(f"\n统计: 正面 {pos_count} 条, 负面 {neg_count} 条 (共 {len(preds)} 条)")
