# -*- coding: utf-8 -*-
"""全局配置：路径、停用词、绘图字体。

注意：本文件必须在 import umap / numba 之前被 import，
因为它会设置 NUMBA_CACHE_DIR 等环境变量（见下）。
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 环境变量：必须在 import umap / numba / huggingface 之前设置
# ---------------------------------------------------------------------------
# 1) NUMBA_CACHE_DIR
#    numba 默认把 JIT 编译缓存放到系统临时目录，并且在 import 阶段会调用
#    tempfile._mkstemp_inner 去"探测"缓存目录是否可写。在部分受限环境
#    （沙箱/多进程/权限收紧的 Windows）里这一步会**永久阻塞**，表现为
#    `import umap` 卡死几十分钟、CPU 却几乎不动。
#    把缓存目录显式指到工程内一个普通目录即可绕过。
_NUMBA_CACHE = os.path.join(ROOT, "_cache_numba")
os.makedirs(_NUMBA_CACHE, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", _NUMBA_CACHE)

# 2) HF_HOME：SentenceTransformer / BERTopic 默认会写用户主目录，
#    受限环境下会抛 PermissionError；指到工程内目录更稳。
_HF_HOME = os.path.join(ROOT, "_cache_hf")
os.makedirs(_HF_HOME, exist_ok=True)
os.environ.setdefault("HF_HOME", _HF_HOME)
# 国内网络可换成镜像：export HF_ENDPOINT=https://hf-mirror.com

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
PROC = os.path.join(DATA, "processed")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
NET = os.path.join(OUT, "net")
HTML = os.path.join(OUT, "html")
MODEL = os.path.join(ROOT, "models")
for d in (RAW, PROC, OUT, FIG, TAB, NET, HTML, MODEL):
    os.makedirs(d, exist_ok=True)

ARTICLES_JSON = os.path.join(PROC, "articles.json")      # 清洗后的文章列表
SENT_JSON = os.path.join(PROC, "sentences.json")         # 句级语料（分句后）
TOKENS_PKL = os.path.join(PROC, "tokens.pkl")            # 分词结果


def set_cn_font():
    """让 matplotlib 正常显示中文与负号。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "Arial Unicode MS"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    return plt


# 停用词：通用虚词 + 政论文本高频但无主题区分度的词（可按需增删）
#
# 为什么"政论文本高频无区分度"这一行很重要：
#   政论文本里「革命」「中国」「人民」「群众」「斗争」「战争」出现频率极高，
#   但它们**在所有文章里都高**，没有区分度。留着会让：
#     · 关键词 Top15 全被这几词占满（看不出任何主题差异）
#     · 共词网络变成一团毛球（每两个词都共现）
#   所以必须按**领域**维护停用词，不能只用通用停用词表。
#   这是报告里可以写的"调参过程"：对比通用表 vs 领域表的网络密度差异。
#
# 第二组补充（实测漏出来的虚词组合）：
#   分词后仍会留下"不能""应当""这种""不是""及其"这类**跨词性的虚词搭配**，
#   jieba 会把它们切成独立的词且词性通过过滤。必须在停用词层面补掉。
STOPWORDS = set("""
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 自己 这 那 这个 那个 这些 那些
之 也 在 有 我 你 他 她 它 们 不 很 到 说 要 去 会 可以 但 但是 因为 所以 如果 虽然 然而
并且 以及 对于 关于 由于 因此 于是 然后 还是 就是 这样 那样 怎样 什么 为什么 怎么
一 二 三 四 五 六 七 八 九 十 百 千 万 亿 第 个 些 种 次 年 月 日 时 期
上 下 前 后 中 内 外 里 间 边 处 方 面 点 部分 一切 任何 所有 每 各 某
必须 应该 需要 能够 可能 已经 正在 将要 曾经 一直 仍然 更加 非常 十分 极其 比较
问题 情况 方面 工作 事情 东西 地方 时候 过程 结果 原因 办法 方法 条件 关系 作用
进行 实现 成为 作为 具有 存在 发生 出现 表示 认为 指出 强调 提出 采取 实行 得到
革命 中国 人民 群众 中国共产党 共产党 国民党 帝国主义 反动派 阶级 斗争 战争 同志们
不能 不是 不过 不少 不但 不仅 不论 不管 不断 不再 应当 应该 这种 那种
及其 并且 而且 或者 以及 以为 以来 以后 以前 以上 以下 左右 之间 之中 之内 之外
一切 一般 一定 一样 一些 有些 有的 整个 全体 全部 各种 各类 各项 积极 坚决 完全
可能 必要 主要 重要 基本 直接 间接 具体 实际 真正 显然 当然 仍然 只是 只有
""".split())


# 关键词：只保留这些词性（jieba 词性标注）
ALLOW_POS = ("n", "nr", "ns", "nt", "nz", "vn", "v", "a", "an", "j", "l", "i")

# 正则：清洗用
RE_FOOTNOTE = re.compile(r"〔\s*\d+\s*〕|\[\s*\d+\s*\]|【\s*\d+\s*】")
RE_PAREN = re.compile(r"[（(][^）)]{0,40}[）)]")
RE_SPACE = re.compile(r"[ \t\u3000\xa0]+")
RE_DATE = re.compile(r"^(一九|一八|二〇)[一二三四五六七八九〇零十]{2,4}年")
