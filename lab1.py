import stanza

# 1. 初始化 Pipeline (包含分句、词性标注、依存分析、成分分析、命名实体识别、情感分析、语言检测)
# 英文 Pipeline
nlp_en = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma,depparse,constituency,ner,sentiment')
# 中文 Pipeline
nlp_zh = stanza.Pipeline(lang='zh-hans', processors='tokenize,pos,lemma,depparse,constituency,ner,sentiment')

# 示例输入
text_en = "Barack Obama was born in Hawaii. He is the 44th president of the USA."
text_zh = "周杰伦出生于台湾。他是一位非常有才华的歌手。"

def run_analysis(nlp, text, lang_label):
    print(f"\n--- {lang_label} 分析结果 ---")
    doc = nlp(text)
    
    # 1) & 2) 分句 [cite: 80, 81]
    for i, sentence in enumerate(doc.sentences):
        print(f"句子 {i+1}: {sentence.text}")
        
        # 3) & 4) 词性标注 [cite: 82, 83]
        print("词性标注:", [(word.text, word.upos) for word in sentence.words])
        
        # 5) 依存句法分析 [cite: 84]
        print("依存句法:")
        sentence.print_dependencies()
        
        # 6) 成分句法分析 [cite: 85]
        print("成分句法树:", sentence.constituency)
        
        # 7) 命名实体识别 [cite: 86]
        print("命名实体:", [(ent.text, ent.type) for ent in sentence.ents])
        
        # 8) 情绪分析 [cite: 87]
        print("情绪得分 (0-2):", sentence.sentiment)

# 执行分析
run_analysis(nlp_en, text_en, "英文")
run_analysis(nlp_zh, text_zh, "中文")

# 9) 语言检测 [cite: 88]
lang_nlp = stanza.Pipeline(lang='multilingual', processors='langid')
doc_lang = lang_nlp("This is an English sentence.")
print(f"\n检测语言: {doc_lang.lang}")

# 10) 词频统计 [cite: 89]
from collections import Counter
words = [word.text for sent in nlp_zh(text_zh).sentences for word in sent.words]
print("\n中文词频统计:", Counter(words))