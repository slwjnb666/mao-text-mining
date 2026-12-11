# 毛泽东著作文本挖掘与分析平台

基于求是网《毛泽东选集》第 1—4 卷（144 篇 / 619,959 字）的中文文本挖掘实验，
包含关键词抽取、共词网络、词嵌入、主题模型、降维可视化、文本分类聚类、
知识图谱与 RAG 问答共九个模块的交互式演示。

## 在线访问

Streamlit Community Cloud 部署后地址形如：
`https://<你的用户名>-<仓库名>-<随机后缀>.streamlit.app`

## 九个功能模块

| # | 模块 | 方法 |
|---|---|---|
| ① | 语料概览 | 篇长分布、卷次规模、144 篇文章清单 |
| ② | 关键词抽取 | TF-IDF / TextRank / KeyBERT 三法对比（Jaccard 量化） |
| ③ | 共词网络 | 句子级共现，50 节点 / 319 边，Louvain 4 社区 |
| ④ | 语义相似度 | Word2Vec / fastText 词向量，相似度矩阵与类比 |
| ⑤ | 主题分析 | LDA（K 值搜索 + pyLDAvis）+ BERTopic |
| ⑥ | 降维可视化 | TF-IDF / LDA / Word2Vec × t-SNE / UMAP |
| ⑦ | 分类与聚类 | 7 个 sklearn Pipeline，混淆矩阵、轮廓系数 |
| ⑧ | 知识图谱 | 96 实体 / 444 关系的交互式图谱 |
| ⑨ | 智能问答 | RAG 检索，返回原文依据 |

## 架构说明（重要）

本应用是**静态展示型**：

- 所有模型训练与数值计算已在本地离线完成，结果存入 `outputs/`
- 页面只负责读取与可视化，**不重新训练任何模型**
- 因此云端无需 GPU、无需下载预训练权重，构建 1—2 分钟即可启动
- `requirements.txt` 刻意不含 `torch` / `bertopic` / `umap-learn` / `gensim` /
  `jieba` —— 它们只用于离线的 01~09 脚本。若误加，构建会因数百 MB 依赖而变慢甚至超时

## 本地运行

```bash
pip install -r requirements.txt
streamlit run 11_app.py
```

## 数据结构

```
11_app.py                  Streamlit 主程序（九个页面）
config.py                  路径与字体配置
10_rag.py                  RAG 检索模块（被第⑨页 import）
outputs/tables/            28 个 CSV/JSON 结果表
outputs/figures/           15 张 PNG 图
outputs/html/              pyLDAvis / BERTopic 交互图
outputs/net/               GraphML 与网络 JSON
outputs/rag_index.json     2573 个文本块检索索引
data/processed/articles.json  144 篇清洗后全文（页面①用）
```

## 数据来源

求是网《毛泽东选集》第 1—4 卷：`https://www.qstheory.cn/books/2019-07/31/`
