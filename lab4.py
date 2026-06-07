"""
实验四：序列标注与命名实体识别（NER）

在 CoNLL-2003 数据集上对比规则方法、CRF 和 BERT 预训练模型。
运行后生成：
  - lab4_ner_comparison.txt：实验结果与实体识别示例
  - lab4_ner_metrics.csv：三种方法的指标对比表
"""

import argparse
import csv
import re
from pathlib import Path

import torch
from datasets import load_dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn_crfsuite import CRF
from transformers import AutoModelForTokenClassification, AutoTokenizer


NER_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
POS_LABELS = [
    '"', "''", "#", "$", "(", ")", ",", ".", ":", "``", "CC", "CD", "DT", "EX",
    "FW", "IN", "JJ", "JJR", "JJS", "LS", "MD", "NN", "NNP", "NNPS", "NNS", "NN|SYM",
    "PDT", "POS", "PRP", "PRP$", "RB", "RBR", "RBS", "RP", "SYM", "TO", "UH", "VB",
    "VBD", "VBG", "VBN", "VBP", "VBZ", "WDT", "WP", "WP$", "WRB",
]


def parse_args():
    parser = argparse.ArgumentParser(description="实验四：三种命名实体识别方法对比")
    parser.add_argument("--train-size", type=int, default=3000, help="CRF 训练样本数")
    parser.add_argument("--test-size", type=int, default=500, help="规则方法和 CRF 测试样本数")
    parser.add_argument("--bert-test-size", type=int, default=200, help="BERT 测试样本数")
    parser.add_argument("--bert-batch-size", type=int, default=16, help="BERT 推理批大小")
    parser.add_argument("--output", default="lab4_ner_comparison.txt", help="文本结果输出路径")
    parser.add_argument("--metrics-csv", default="lab4_ner_metrics.csv", help="指标 CSV 输出路径")
    return parser.parse_args()


def normalize_entity_type(label):
    label = label.upper()
    aliases = {"PERSON": "PER", "LOCATION": "LOC", "ORGANIZATION": "ORG"}
    return aliases.get(label, label)


def labels_from_ids(ids):
    return [NER_LABELS[index] for index in ids]


def pos_from_ids(ids):
    return [POS_LABELS[index] if index < len(POS_LABELS) else "UNK" for index in ids]


def word2features(sentence, index):
    """提取当前词、上下文、词性、前后缀和字形特征。"""
    word, postag, _ = sentence[index]
    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
        "word.prefix2": word[:2],
        "word.prefix3": word[:3],
        "word.suffix2": word[-2:],
        "word.suffix3": word[-3:],
        "postag": postag,
        "postag[:2]": postag[:2],
    }
    if index > 0:
        previous, previous_pos, _ = sentence[index - 1]
        features.update({
            "-1:word.lower": previous.lower(),
            "-1:word.istitle": previous.istitle(),
            "-1:word.isupper": previous.isupper(),
            "-1:postag": previous_pos,
        })
    else:
        features["BOS"] = True
    if index < len(sentence) - 1:
        following, following_pos, _ = sentence[index + 1]
        features.update({
            "+1:word.lower": following.lower(),
            "+1:word.istitle": following.istitle(),
            "+1:word.isupper": following.isupper(),
            "+1:postag": following_pos,
        })
    else:
        features["EOS"] = True
    return features


def sentence_features(sentence):
    return [word2features(sentence, index) for index in range(len(sentence))]


def rule_based_ner(tokens):
    """使用词形、上下文和词典后缀规则生成 BIO 标签。"""
    text = " ".join(tokens)
    predictions = ["O"] * len(tokens)
    token_spans = []
    cursor = 0
    for token in tokens:
        start = text.find(token, cursor)
        token_spans.append((start, start + len(token)))
        cursor = start + len(token)

    patterns = [
        ("PER", r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"),
        ("PER", r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"),
        ("LOC", r"\b(?:[A-Z][a-z]+\s+)*(?:City|States|Kingdom|Republic|Islands?)\b"),
        ("LOC", r"\b(?:in|to|from|at|near)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b"),
        ("ORG", r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b"),
        ("ORG", r"\b(?:[A-Z][A-Za-z.-]*\s+)*(?:Corp|Corporation|Inc|Ltd|Group|Bank|University|Institute)\b"),
        ("MISC", r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b"),
        ("MISC", r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b"),
    ]

    for entity_type, pattern in patterns:
        for match in re.finditer(pattern, text):
            start, end = match.span(1) if match.lastindex else match.span()
            matched = [
                index for index, (token_start, token_end) in enumerate(token_spans)
                if token_start >= start and token_end <= end
            ]
            for offset, index in enumerate(matched):
                if predictions[index] == "O":
                    prefix = "B" if offset == 0 else "I"
                    predictions[index] = f"{prefix}-{entity_type}"
    return predictions


def repair_bio(labels):
    """保证 I 标签前存在同类型 B/I 标签，使输出满足 BIO 约束。"""
    repaired = []
    previous_type = None
    for label in labels:
        if label == "O":
            repaired.append(label)
            previous_type = None
            continue
        prefix, entity_type = label.split("-", 1)
        if prefix == "I" and previous_type != entity_type:
            prefix = "B"
        repaired.append(f"{prefix}-{entity_type}")
        previous_type = entity_type
    return repaired


def predict_bert(model, tokenizer, records, device, batch_size):
    """利用 fast tokenizer 的 word_ids 将 BERT 子词预测对齐回原始 token。"""
    all_predictions = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        token_lists = [record["tokens"] for record in batch]
        encoded = tokenizer(
            token_lists,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        word_ids = [encoded.word_ids(batch_index=i) for i in range(len(batch))]
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            predicted_ids = model(**model_inputs).logits.argmax(dim=-1).cpu().tolist()

        for record, ids, aligned_word_ids in zip(batch, predicted_ids, word_ids):
            labels = ["O"] * len(record["tokens"])
            seen = set()
            for predicted_id, word_id in zip(ids, aligned_word_ids):
                if word_id is None or word_id in seen or word_id >= len(labels):
                    continue
                seen.add(word_id)
                raw_label = model.config.id2label[predicted_id]
                if raw_label != "O":
                    prefix, entity_type = raw_label.split("-", 1)
                    labels[word_id] = f"{prefix}-{normalize_entity_type(entity_type)}"
            all_predictions.append(repair_bio(labels))
    return all_predictions


def metrics_for(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def entities_from_bio(tokens, labels):
    entities = []
    current_tokens = []
    current_type = None
    for token, label in zip(tokens + [""], labels + ["O"]):
        if label == "O":
            if current_tokens:
                entities.append((" ".join(current_tokens), current_type))
                current_tokens, current_type = [], None
            continue
        prefix, entity_type = label.split("-", 1)
        if prefix == "B" or entity_type != current_type:
            if current_tokens:
                entities.append((" ".join(current_tokens), current_type))
            current_tokens, current_type = [token], entity_type
        else:
            current_tokens.append(token)
    return entities


def format_examples(records, true_labels, rule_preds, crf_preds, bert_preds, count=3):
    lines = []
    for index in range(min(count, len(records))):
        tokens = records[index]["tokens"]
        lines.extend([
            f"示例 {index + 1}: {' '.join(tokens)}",
            f"  真实实体: {entities_from_bio(tokens, true_labels[index])}",
            f"  规则方法: {entities_from_bio(tokens, rule_preds[index])}",
            f"  CRF预测 : {entities_from_bio(tokens, crf_preds[index])}",
            f"  BERT预测: {entities_from_bio(tokens, bert_preds[index])}",
            "",
        ])
    return lines


def main():
    args = parse_args()
    print("正在加载 CoNLL-2003 数据集...")
    dataset = load_dataset("lhoestq/conll2003")
    train_records = list(dataset["train"].select(range(min(args.train_size, len(dataset["train"])))))
    test_records = list(dataset["test"].select(range(min(args.test_size, len(dataset["test"])))))
    bert_count = min(args.bert_test_size, len(test_records))
    eval_records = test_records[:bert_count]

    train_sentences = [
        list(zip(item["tokens"], pos_from_ids(item["pos_tags"]), labels_from_ids(item["ner_tags"])))
        for item in train_records
    ]
    test_sentences = [
        list(zip(item["tokens"], pos_from_ids(item["pos_tags"]), labels_from_ids(item["ner_tags"])))
        for item in eval_records
    ]
    y_train = [[label for _, _, label in sentence] for sentence in train_sentences]
    y_true = [[label for _, _, label in sentence] for sentence in test_sentences]

    print(f"正在训练 CRF（训练集 {len(train_sentences)} 条）...")
    crf = CRF(
        algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit([sentence_features(sentence) for sentence in train_sentences], y_train)
    crf_predictions = crf.predict([sentence_features(sentence) for sentence in test_sentences])

    print("正在执行规则方法...")
    rule_predictions = [rule_based_ner(item["tokens"]) for item in eval_records]

    model_name = "dslim/bert-base-NER"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在加载并评估 BERT（测试集 {len(eval_records)} 条，设备 {device}）...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_name).to(device)
    model.eval()
    bert_predictions = predict_bert(model, tokenizer, eval_records, device, args.bert_batch_size)

    results = {
        "规则方法 (Regex)": metrics_for(y_true, rule_predictions),
        "条件随机场 (CRF)": metrics_for(y_true, crf_predictions),
        "预训练模型 (BERT)": metrics_for(y_true, bert_predictions),
    }

    lines = [
        "实验四：序列标注与命名实体识别（NER）实验结果",
        "=" * 72,
        f"数据集: CoNLL-2003 | CRF训练样本: {len(train_records)} | 统一测试样本: {len(eval_records)}",
        f"BERT模型: {model_name} | 运行设备: {device}",
        "",
        "三种方法性能对比（实体级严格匹配）",
        "-" * 72,
        f"{'方法':<24}{'Precision':>14}{'Recall':>14}{'F1':>14}",
        "-" * 72,
    ]
    for method, values in results.items():
        lines.append(
            f"{method:<24}{values['precision']:>14.4f}{values['recall']:>14.4f}{values['f1']:>14.4f}"
        )
    lines.extend([
        "-" * 72,
        "",
        "BERT 实体级分类报告",
        classification_report(y_true, bert_predictions, digits=4, zero_division=0),
        "",
        "实体识别结果示例",
        "-" * 72,
        *format_examples(eval_records, y_true, rule_predictions, crf_predictions, bert_predictions),
        "实验结论",
        "1. 规则方法无需训练、速度快且可解释，但依赖人工模式，召回率通常较低。",
        "2. CRF 结合词形、词性和上下文特征，可学习标签转移关系，整体效果稳定。",
        "3. BERT 利用预训练上下文表示并按子词对齐原始 token，通常具有最佳泛化能力。",
    ])

    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    with open(args.metrics_csv, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["方法", "Precision", "Recall", "F1"])
        for method, values in results.items():
            writer.writerow([method, f"{values['precision']:.4f}", f"{values['recall']:.4f}", f"{values['f1']:.4f}"])

    print("\n".join(lines[:17]))
    print(f"\n结果已保存至 {args.output} 和 {args.metrics_csv}")


if __name__ == "__main__":
    main()
