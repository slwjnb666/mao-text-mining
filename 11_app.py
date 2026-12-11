# -*- coding: utf-8 -*-
"""
11_app.py —— Streamlit 交互式可视化平台（一页看完全部成果）。

启动：streamlit run 11_app.py
（先跑完 01~09 生成 outputs/ 里的表格和图）

页面结构：
  ① 语料概览   ② 关键词对比   ③ 共词网络（交互）  ④ 语义相似度
  ⑤ 主题分析（LDA 交互图 + BERTopic）  ⑥ 降维可视化  ⑦ 分类聚类评估
  ⑧ 知识图谱（交互，pyvis）  ⑨ RAG 智能问答
"""
import json
import os

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
HTML = os.path.join(OUT, "html")
NET = os.path.join(OUT, "net")

st.set_page_config(page_title="毛泽东著作文本分析平台", page_icon="📚",
                   layout="wide", initial_sidebar_state="expanded")


@st.cache_data
def load_csv(name, **kw):
    p = os.path.join(TAB, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


@st.cache_data
def load_json(name):
    p = os.path.join(TAB, name) if not name.startswith("outputs") else os.path.join(BASE, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def img(name, caption=None):
    p = os.path.join(FIG, name)
    if os.path.exists(p):
        st.image(p, caption=caption, use_container_width=True)
    else:
        st.info(f"缺少 {name}，请先运行对应脚本。")


# ============================================================ 侧边栏
st.sidebar.title("📚 毛泽东著作文本挖掘")
st.sidebar.caption("数据来源：求是网《毛泽东选集》第 1—4 卷")
page = st.sidebar.radio("功能模块", [
    "① 语料概览", "② 关键词抽取", "③ 共词网络", "④ 语义相似度",
    "⑤ 主题分析", "⑥ 降维可视化", "⑦ 分类与聚类", "⑧ 知识图谱", "⑨ 智能问答",
])

# ============================================================ ① 概览
if page == "① 语料概览":
    st.header("① 语料概览")
    stat = load_csv("corpus_stats.csv")
    # 注意：这里曾经写成 load_json("outputs/data/processed/articles.json")，
    # 而 load_json 对以 "outputs" 开头的名字是 os.path.join(BASE, name)，
    # 于是拼出 <BASE>/outputs/data/processed/articles.json —— 该路径不存在，
    # arts 恒为 None，下面的"文章清单"表格永远不会显示。
    # 正确位置是 <BASE>/data/processed/articles.json。
    _arts_p = os.path.join(BASE, "data", "processed", "articles.json")
    arts = json.load(open(_arts_p, encoding="utf-8")) if os.path.exists(_arts_p) else None
    if stat is None:
        st.error("请先运行 02_clean.py")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("文章数", len(stat))
    c2.metric("总字数", f"{stat['chars'].sum():,}")
    c3.metric("平均篇长", f"{stat['chars'].mean():.0f} 字")
    c4.metric("词表规模", f"{sum(stat['n_unique']):,}")

    st.subheader("各卷规模")
    g = stat.groupby("volume").agg(篇数=("doc_id", "count"),
                                   总字数=("chars", "sum")).reset_index()
    st.plotly_chart(px.bar(g, x="volume", y="总字数", text="篇数",
                           title="各卷总字数"), use_container_width=True)

    st.subheader("篇长分布")
    fig = px.scatter(stat, x="date", y="chars", size="n_tokens", color="volume",
                     hover_name="title", title="写作时间与篇幅")
    fig.update_xaxes(categoryorder="category ascending")
    st.plotly_chart(fig, use_container_width=True)

    if arts:
        st.subheader("文章清单")
        st.dataframe(pd.DataFrame([{"标题": a["title"], "卷次": a["volume"],
                                    "日期": a["date"], "字数": len(a["text"]),
                                    "链接": a["url"]} for a in arts]),
                     use_container_width=True, height=420)

# ============================================================ ② 关键词
elif page == "② 关键词抽取":
    st.header("② 关键词抽取：TF-IDF / TextRank / KeyBERT")
    col = st.columns(3)
    for c, name in zip(col, ["tfidf", "textrank", "keybert"]):
        df = load_csv(f"keywords_{name}.csv")
        with c:
            if df is None:
                st.info(f"{name} 未运行")
            else:
                fig = px.bar(df.head(18).iloc[::-1], x="score", y="keyword",
                             orientation="h", title=name.upper(),
                             height=520)
                fig.update_layout(yaxis_title="", xaxis_title="权重")
                st.plotly_chart(fig, use_container_width=True)

    st.subheader("三法一致性")
    cmp = load_csv("keywords_compare.csv")
    if cmp is not None:
        st.dataframe(cmp, use_container_width=True)

# ============================================================ ③ 共词网络
elif page == "③ 共词网络":
    st.header("③ 共词网络分析")
    gp = os.path.join(NET, "cooc_network.graphml")
    if not os.path.exists(gp):
        st.error("请先运行 04_cooccurrence.py")
        st.stop()

    G = nx.read_graphml(gp)
    G = nx.Graph(G)

    c1, c2 = st.columns([3, 1])
    with c2:
        min_w = st.slider("最小共现次数", 1, 30, 3)
        top_n = st.slider("显示节点数", 10, G.number_of_nodes(), 40)
        layout_name = st.selectbox("布局", ["spring", "kamada_kawai", "circular"])
        show_labels = st.checkbox("显示标签", True)

    H = nx.Graph((u, v, d) for u, v, d in G.edges(data=True)
                 if float(d.get("weight", 1)) >= min_w)
    H.remove_nodes_from(list(nx.isolates(H)))
    if H.number_of_nodes() > top_n:
        keep = sorted(dict(H.degree(weight="weight")).items(),
                      key=lambda x: -x[1])[:top_n]
        H = H.subgraph([k for k, _ in keep]).copy()

    pos = {"spring": nx.spring_layout(H, seed=42, weight="weight", k=0.7),
           "kamada_kawai": nx.kamada_kawai_layout(H),
           "circular": nx.circular_layout(H)}[layout_name]

    edge_x, edge_y = [], []
    for u, v in H.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]
    deg = dict(H.degree(weight="weight"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                             line=dict(width=0.6, color="#bbb"),
                             hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in H.nodes()], y=[pos[n][1] for n in H.nodes()],
        mode="markers+text" if show_labels else "markers",
        text=list(H.nodes()), textposition="top center",
        marker=dict(size=[8 + deg[n] * 1.2 for n in H.nodes()],
                    color=[deg[n] for n in H.nodes()],
                    colorscale="Viridis", showscale=True),
        customdata=[[deg[n], H.degree(n)] for n in H.nodes()],
        hovertemplate="%{text}<br>加权度 %{customdata[0]}<br>度 %{customdata[1]}<extra></extra>",
        textfont=dict(size=10)))
    fig.update_layout(showlegend=False, height=650,
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=30, b=10),
                      title=f"共词网络（{H.number_of_nodes()} 节点 / {H.number_of_edges()} 边）")
    with c1:
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("网络整体特征")
    summ = load_csv("network_summary.csv", index_col=0)
    if summ is not None:
        st.dataframe(summ.T, use_container_width=True)

    st.subheader("节点中心性")
    met = load_csv("network_metrics.csv", index_col=0)
    if met is not None:
        st.dataframe(met.head(30), use_container_width=True)

    st.subheader("社区划分")
    com = load_csv("network_communities.csv")
    if com is not None:
        st.dataframe(com, use_container_width=True)

# ============================================================ ④ 语义相似度
elif page == "④ 语义相似度":
    st.header("④ 词嵌入与语义相似度")
    sim = load_csv("sim_word2vec.csv", index_col=0)
    if sim is None:
        st.error("请先运行 05_embeddings.py")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        words = st.multiselect("选择关键词（≤15）", list(sim.columns),
                               default=list(sim.columns)[:8])
        if len(words) >= 2:
            sub = sim.loc[words, words]
            fig = px.imshow(sub, text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, aspect="auto",
                            title="余弦相似度矩阵")
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        pairs = load_csv("similar_pairs.csv")
        if pairs is not None:
            st.subheader("最相似词对")
            st.dataframe(pairs.head(20), use_container_width=True)
        ana = load_csv("analogy_results.csv")
        if ana is not None:
            st.subheader("类比测试")
            st.dataframe(ana, use_container_width=True)

    st.subheader("词向量空间投影")
    img("fig_embedding_scatter.png")

# ============================================================ ⑤ 主题
elif page == "⑤ 主题分析":
    st.header("⑤ 主题分析：LDA 与 BERTopic")
    tab1, tab2, tab3 = st.tabs(["LDA 主题词", "pyLDAvis 交互图", "BERTopic"])

    with tab1:
        topics = load_csv("lda_topics.csv")
        if topics is not None:
            for _, r in topics.iterrows():
                st.markdown(f"**主题 T{int(r['topic'])}**：{r['top_words']}")
        ks = load_csv("lda_k_search.csv")
        if ks is not None:
            fig = px.line(ks, x="k", y="coherence_cv", markers=True,
                          title="LDA 主题数选择（c_v 一致性）")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(ks, use_container_width=True)

    with tab2:
        p = os.path.join(HTML, "lda_vis.html")
        if os.path.exists(p):
            st.components.v1.html(open(p, encoding="utf-8").read(),
                                  height=800, scrolling=True)
        else:
            st.info("请先运行 07_topics.py 生成 pyLDAvis。")

    with tab3:
        info = load_csv("bertopic_topics.csv")
        if info is not None:
            st.dataframe(info.head(20), use_container_width=True)
        p = os.path.join(HTML, "bertopic_barchart.html")
        if os.path.exists(p):
            st.components.v1.html(open(p, encoding="utf-8").read(),
                                  height=700, scrolling=True)

# ============================================================ ⑥ 降维
elif page == "⑥ 降维可视化":
    st.header("⑥ t-SNE / UMAP 降维可视化")
    coords = load_csv("dimreduce_coords.csv")
    if coords is None:
        st.error("请先运行 08_dimreduce.py")
        st.stop()

    c1, c2 = st.columns(2)
    method = c1.selectbox("降维方法", sorted(coords["method"].unique()))
    color_by = c2.selectbox("着色", ["volume", "date"])
    sub = coords[coords["method"] == method]

    fig = px.scatter(sub, x="x", y="y", color=color_by, hover_name="title",
                     hover_data=["volume", "date"], height=640,
                     title=f"{method} 投影")
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("各表示对比图")
    img("fig_dr_compare.png")

# ============================================================ ⑦ 分类聚类
elif page == "⑦ 分类与聚类":
    st.header("⑦ 文本分类与聚类")
    st.subheader("分类模型对比（标签=卷次）")
    clf = load_csv("clf_results.csv")
    if clf is not None:
        st.dataframe(clf, use_container_width=True)
        fig = px.bar(clf.melt(id_vars="model",
                              value_vars=["accuracy", "macro_f1"]),
                     x="model", y="value", color="variable", barmode="group",
                     title="各模型准确率 / Macro-F1")
        st.plotly_chart(fig, use_container_width=True)
        img("fig_confusion_matrix.png", "最佳模型混淆矩阵")

    st.subheader("聚类评估")
    clu = load_csv("cluster_results.csv")
    if clu is not None:
        st.dataframe(clu, use_container_width=True)
        img("fig_cluster_silhouette.png")

# ============================================================ ⑧ 知识图谱
elif page == "⑧ 知识图谱":
    st.header("⑧ 知识图谱（提示词工程 + 实体关系抽取）")
    p = os.path.join(NET, "kg_mao.json")
    if not os.path.exists(p):
        st.error("请先运行 06_kg_prompt.py")
        st.stop()

    data = json.load(open(p, encoding="utf-8"))
    nodes = pd.DataFrame(data["nodes"])
    links = pd.DataFrame(data["links"])

    c1, c2 = st.columns([1, 2])
    with c1:
        types = ["全部"] + sorted(nodes["type"].dropna().unique().tolist())
        t = st.selectbox("按实体类型过滤", types)
        st.metric("节点数", len(nodes))
        st.metric("关系数", len(links))
        st.dataframe(links["relation"].value_counts().rename("次数"),
                     use_container_width=True)

    show_nodes = nodes if t == "全部" else nodes[nodes["type"] == t]
    ids = set(show_nodes["id"])
    show_links = links[links["source"].isin(ids) & links["target"].isin(ids)]

    G = nx.DiGraph()
    for _, r in show_nodes.iterrows():
        G.add_node(str(r["id"]), type=r.get("type", ""))
    for _, r in show_links.iterrows():
        G.add_edge(str(r["source"]), str(r["target"]),
                   relation=r.get("relation", ""))
    pos = nx.spring_layout(G, seed=42, k=0.9)

    ex, ey = [], []
    for u, v in G.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                             line=dict(width=0.7, color="#ccc"), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in G.nodes()], y=[pos[n][1] for n in G.nodes()],
        mode="markers+text", text=list(G.nodes()), textposition="top center",
        marker=dict(size=[12 + G.degree(n) * 3 for n in G.nodes()],
                    color=[G.degree(n) for n in G.nodes()],
                    colorscale="Plasma", showscale=True),
        hovertemplate="%{text}<extra></extra>", textfont=dict(size=10)))
    fig.update_layout(height=680, showlegend=False,
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=30, b=10))
    with c2:
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("实体表")
    st.dataframe(nodes.sort_values("freq", ascending=False)
                 if "freq" in nodes else nodes, use_container_width=True)

# ============================================================ ⑨ 问答
elif page == "⑨ 智能问答":
    st.header("⑨ RAG 智能问答")
    st.caption("基于《毛泽东选集》全文检索 + 可选大模型生成")

    @st.cache_resource
    def get_index():
        p = os.path.join(OUT, "rag_index.json")
        if not os.path.exists(p):
            return None
        return json.load(open(p, encoding="utf-8"))

    records = get_index()
    if records is None:
        st.error("请先运行 python 10_rag.py --rebuild 构建索引")
        st.stop()

    @st.cache_resource
    def get_retriever():
        import sys
        sys.path.insert(0, BASE)
        from importlib import import_module
        rag = import_module("10_rag")
        return rag.Retriever(records, use_dense=False)

    retriever = get_retriever()

    q = st.text_input("请输入问题", "毛泽东如何论述农民在革命中的作用？")
    top_k = st.slider("检索片段数", 1, 10, 5)

    if st.button("提问") and q.strip():
        with st.spinner("检索中..."):
            hits = retriever.search(q, top_k)
        st.subheader("检索到的原文依据")
        for h in hits:
            with st.expander(f"[{h['score']:.3f}] {h['title']}（{h['date']}）"):
                st.write(h["text"])
                st.caption(h["url"])

        st.subheader("生成回答")
        os.environ.setdefault("LLM_BASE_URL", st.session_state.get("base_url", ""))
        ans = None
        try:
            from importlib import import_module
            rag = import_module("10_rag")
            ctx = "\n\n".join(f"【{h['title']}】{h['text']}" for h in hits)
            ans = rag.call_llm(rag.RAG_TMPL.format(context=ctx, question=q))
        except Exception as e:
            st.warning(f"LLM 调用失败：{e}")
        if ans:
            st.markdown(ans)
        else:
            st.info("未配置 LLM（环境变量 LLM_BASE_URL / LLM_API_KEY），"
                    "以上为检索结果，可直接作为抽取式回答。")

st.sidebar.markdown("---")
st.sidebar.caption("© 数据分析与可视化课程实验 · 毛泽东著作文本挖掘")
