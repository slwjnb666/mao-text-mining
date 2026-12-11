# -*- coding: utf-8 -*-
"""
10_rag.py —— RAG 检索增强问答系统（命令行版）。

极简实现（无需联网即可跑通，答案质量一般但流程完整）：
  1) 语料：文章按段切块（chunk），重叠滑动窗口；
  2) 向量化：TF-IDF（默认，零依赖）或 sentence-transformers（更好，需下载）；
  3) 检索：余弦相似度 Top-k；
  4) 生成：拼提示词调用 LLM（OpenAI 兼容接口）。没有 API Key 时，
     回退成"抽取式回答"——直接把最相关的原文片段返回（仍是可用的 RAG 演示）。

生产级替换路径（报告里可写进"改进方向"）：
  - 向量库：chromadb / faiss（pip install chromadb faiss-cpu）
  - 切块：按标题层级切，保留元数据（卷次、写作时间）
  - 重排：bge-reranker 对 Top-50 重排
  - 混合检索：BM25 + 向量，RRF 融合

运行：
  python 10_rag.py                 # 交互问答
  python 10_rag.py -q "毛泽东如何论述农民的作用？"
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import ARTICLES_JSON, OUT
def load_articles():
    """读取清洗后的文章列表。

    这里自行实现而非 from utils import：utils 顶层会 import jieba，
    而本模块只需读 json。这样第⑨页问答就不必把分词依赖带上云端。
    """
    if not os.path.exists(ARTICLES_JSON):
        raise SystemExit("未找到 data/processed/articles.json，请先运行 02_clean.py")
    with open(ARTICLES_JSON, encoding="utf-8") as f:
        arts = json.load(f)
    if not arts:
        raise SystemExit("未找到 data/processed/articles.json，请先运行 02_clean.py")
    return arts

CHUNK_SIZE = 350       # 每块字数
CHUNK_OVERLAP = 80
TOP_K = 5
INDEX_PATH = os.path.join(OUT, "rag_index.json")


# ------------------------------------------------------------------ 切块
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """按句子边界滑动切块，避免把句子切断。"""
    sents = re.split(r"(?<=[。！？；])", text)
    chunks, buf = [], ""
    for s in sents:
        if not s.strip():
            continue
        if len(buf) + len(s) <= size:
            buf += s
        else:
            if buf:
                chunks.append(buf)
            buf = buf[-overlap:] + s if overlap else s
    if buf.strip():
        chunks.append(buf)
    return [c for c in chunks if len(c) > 40]


def build_index(articles):
    records = []
    for a in articles:
        for k, ch in enumerate(chunk_text(a["text"])):
            records.append({"chunk_id": f"{a['title']}#{k}", "text": ch,
                            "title": a["title"], "volume": a["volume"],
                            "date": a["date"], "url": a["url"]})
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    return records


# ------------------------------------------------------------------ 检索
class Retriever:
    def __init__(self, records, use_dense=False):
        self.records = records
        self.texts = [r["text"] for r in records]
        self.use_dense = use_dense
        if use_dense:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer("shibing624/text2vec-base-chinese")
            self.matrix = self.embedder.encode(self.texts, normalize_embeddings=True,
                                               show_progress_bar=True)
        else:
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                                       max_features=60000, sublinear_tf=True)
            self.matrix = self.vec.fit_transform(self.texts)

    def search(self, query, top_k=TOP_K, max_per_doc=2):
        """检索 Top-k 片段，并做**按篇去重**。

        为什么必须去重：语料里有一篇 2.7 万字的《关于若干历史问题的决议》，
        切出上百个块。纯按相似度排序时，前 5 名可能全来自这一篇 —— 上下文
        被同一篇文章塞满，等于放弃了其它 143 篇的证据（本项目实测确实如此）。
        这里限制每篇最多贡献 max_per_doc 个块，保证证据来源分散。
        """
        if self.use_dense:
            q = self.embedder.encode([query], normalize_embeddings=True)
            sim = cosine_similarity(q, self.matrix)[0]
        else:
            q = self.vec.transform([query])
            sim = cosine_similarity(q, self.matrix)[0]
        order = np.argsort(-sim)
        picked, per_doc = [], {}
        for i in order:
            if sim[i] <= 0:
                break
            t = self.records[i]["title"]
            if per_doc.get(t, 0) >= max_per_doc:
                continue
            per_doc[t] = per_doc.get(t, 0) + 1
            picked.append(i)
            if len(picked) >= top_k:
                break
        return [dict(self.records[i], score=float(sim[i])) for i in picked]


# ------------------------------------------------------------------ 生成
RAG_SYSTEM = ("你是研究毛泽东著作的助手。请严格依据给定资料回答，"
              "不要编造；若资料不足以回答，就直接说明。回答最后用【出处】列出引用篇目。")

RAG_TMPL = """资料：
{context}

问题：{question}

要求：
1. 先给出直接结论（1-3 句）；
2. 再分点展开，每点后面用（篇名）标注依据；
3. 不要超出资料范围。"""


def call_llm(prompt, system=RAG_SYSTEM):
    base = os.environ.get("LLM_BASE_URL")
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")
    if not (base and key):
        return None
    import urllib.request
    body = json.dumps({"model": model, "temperature": 0.2,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def answer(question, retriever, top_k=TOP_K, verbose=True):
    hits = retriever.search(question, top_k)
    context = "\n\n".join(
        f"【{h['title']}（{h['date']}）】{h['text']}" for h in hits)
    llm_out = call_llm(RAG_TMPL.format(context=context, question=question))

    if llm_out is None:                  # 无 Key：抽取式回答
        lines = ["（未配置 LLM_API_KEY，以下为检索到的原文依据）\n"]
        for h in hits[:3]:
            lines.append(f"【{h['title']}（{h['date']}）】{h['text'][:220]}...\n")
        llm_out = "".join(lines)

    if verbose:
        print("\n" + "=" * 70)
        print(llm_out.strip())
        print("\n--- 检索到的片段（相似度）---")
        for h in hits:
            print(f"  {h['score']:.3f}  {h['title']}  {h['date']}")
    return {"question": question, "answer": llm_out,
            "sources": [{k: h[k] for k in ("title", "date", "volume", "url", "score")}
                        for h in hits]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", default=None)
    ap.add_argument("--rebuild", action="store_true", help="重建索引")
    ap.add_argument("--dense", action="store_true", help="用句向量检索")
    args = ap.parse_args()

    if args.rebuild or not os.path.exists(INDEX_PATH):
        records = build_index(load_articles())
        print(f"索引已构建：{len(records)} 个文本块 -> {INDEX_PATH}")
    else:
        records = json.load(open(INDEX_PATH, encoding="utf-8"))
        print(f"加载已有索引：{len(records)} 块")

    retriever = Retriever(records, use_dense=args.dense)

    if args.question:
        answer(args.question, retriever)
        return

    print("\n输入问题（回车退出）：")
    while True:
        try:
            q = input("\nQ> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        answer(q, retriever)


if __name__ == "__main__":
    main()
