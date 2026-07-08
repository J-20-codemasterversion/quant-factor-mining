"""
第2层 · 算子层:复现报告(逐鹿三十)的算子体系,作为因子表达式的"积木"。

约定:因子用宽表表示 —— DataFrame[index=date, columns=code]。
  - 时序算子(ts_*)沿 axis=0(时间)滚动
  - 截面算子(cs_*)沿 axis=1(股票)在每个日期内做横截面变换
所有算子输入输出都是同形状的宽表,可任意嵌套组合(这是 GP 搜索的前提)。

对应报告章节:
  3.2.1 基础算子   -> add/sub/mul/safe_div/neg/abs/log/spread/geom_mean/harm_mean
  3.2.2 截面算子   -> cs_rank/cs_zscore/cs_demean
  3.2.3 单变量时序 -> ts_delay/ts_delta/ts_mean/ts_std/ts_max/ts_min/ts_sum/ts_rank/ts_decay
  3.2.4 双变量时序 -> ts_corr/ts_cov/ts_beta
  3.2.5 基本面衍生 -> yoy/qoq/ttm
"""
from __future__ import annotations
import numpy as np
import pandas as pd

EPS = 1e-12

# ============== 3.2.1 基础算子 ==============
def add(x, y): return x + y
def sub(x, y): return x - y
def mul(x, y): return x * y
def neg(x): return -x
def abs_(x): return x.abs()


def safe_div(x, y):
    """带分母保护的比值,降低极端分母导致的异常值(报告:现金流覆盖、估值相对值等)。"""
    return x / (y.where(y.abs() > EPS, np.nan))


def log_(x):
    """符号保留的对数:sign(x)*log(1+|x|),避免负值/0 报错。"""
    return np.sign(x) * np.log1p(x.abs())


def spread(x, y):
    """两变量差异的归一化表达 (x-y)/(|x|+|y|),报告:质量vs风险、短期vs长期强弱。"""
    return (x - y) / (x.abs() + y.abs() + EPS)


def geom_mean(x, y):
    """几何平均,强调两个正向信号共同较高(盈利质量×市场偏好)。"""
    return np.sign(x) * np.sign(y) * np.sqrt((x.abs() + EPS) * (y.abs() + EPS))


def harm_mean(x, y):
    """调和平均,对短板敏感(要求多条件均衡成立的质量结构)。"""
    return 2 * x * y / (x + y + EPS)


# ============== 3.2.2 截面算子(每个日期内,跨股票) ==============
def cs_rank(x):
    """横截面分位排名 [0,1]。消除量纲,最常用。"""
    return x.rank(axis=1, pct=True)


def cs_zscore(x):
    """横截面标准化 (x-mean)/std。"""
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1) + EPS, axis=0)


def cs_demean(x):
    """横截面去均值。"""
    return x.sub(x.mean(axis=1), axis=0)


# ============== 3.2.3 单变量时序算子(沿时间滚动) ==============
def ts_delay(x, d: int = 1):
    """d 日前的值(报告 Ref)。"""
    return x.shift(d)


def ts_delta(x, d: int = 1):
    """与 d 日前的差分。"""
    return x - x.shift(d)


def ts_pct(x, d: int = 1):
    """d 日变化率。"""
    return x / x.shift(d) - 1


def ts_mean(x, w: int = 5):
    return x.rolling(w, min_periods=max(2, w // 2)).mean()


def ts_std(x, w: int = 5):
    return x.rolling(w, min_periods=max(2, w // 2)).std()


def ts_max(x, w: int = 5):
    return x.rolling(w, min_periods=max(2, w // 2)).max()


def ts_min(x, w: int = 5):
    return x.rolling(w, min_periods=max(2, w // 2)).min()


def ts_sum(x, w: int = 5):
    return x.rolling(w, min_periods=max(2, w // 2)).sum()


def ts_rank(x, w: int = 5):
    """过去 w 日内当前值的时序分位(0~1),刻画"当前处于近期什么位置"。"""
    return x.rolling(w, min_periods=max(2, w // 2)).apply(
        lambda s: s.argsort().argsort()[-1] / (len(s) - 1) if len(s) > 1 else np.nan,
        raw=True,
    )


def ts_decay(x, w: int = 5):
    """线性衰减加权平均(近端权重大),报告里用于平滑高频量价噪声。"""
    weights = np.arange(1, w + 1, dtype=float)
    weights /= weights.sum()
    return x.rolling(w, min_periods=max(2, w // 2)).apply(
        lambda s: np.dot(s, weights[-len(s):]) / weights[-len(s):].sum(), raw=True
    )


# ============== 3.2.4 双变量时序关系算子 ==============
def ts_corr(x, y, w: int = 10):
    """滚动相关系数(量价相关:价升量增 vs 价升量缩)。"""
    return x.rolling(w, min_periods=max(3, w // 2)).corr(y)


def ts_cov(x, y, w: int = 10):
    return x.rolling(w, min_periods=max(3, w // 2)).cov(y)


def ts_beta(x, y, w: int = 10):
    """x 对 y 的滚动回归斜率 cov(x,y)/var(y)。"""
    cov = x.rolling(w, min_periods=max(3, w // 2)).cov(y)
    var = y.rolling(w, min_periods=max(3, w // 2)).var()
    return cov / (var + EPS)


# ============== 3.2.5 基本面衍生算子 ==============
def yoy(x, periods: int = 4):
    """同比(默认季频4期=1年):企业经营变化方向。"""
    return x / x.shift(periods) - 1


def qoq(x, periods: int = 1):
    """环比。"""
    return x / x.shift(periods) - 1


def ttm(x, window: int = 4):
    """滚动 4 季求和(TTM),平滑季节性。"""
    return x.rolling(window, min_periods=window).sum()


# 算子白名单(供 GP / LLM 生成时约束,对应报告"算子白名单")
UNARY = [neg, abs_, log_, cs_rank, cs_zscore, cs_demean]
UNARY_WINDOWED = [ts_mean, ts_std, ts_max, ts_min, ts_sum, ts_rank, ts_decay, ts_delay, ts_delta, ts_pct]
BINARY = [add, sub, mul, safe_div, spread, geom_mean, harm_mean]
BINARY_WINDOWED = [ts_corr, ts_cov, ts_beta]


if __name__ == "__main__":
    # 自检:构造一个小宽表,跑几个算子确认无异常
    rng = pd.date_range("2024-01-01", periods=20)
    cols = ["A", "B", "C"]
    x = pd.DataFrame(np.random.randn(20, 3).cumsum(0), index=rng, columns=cols)
    y = pd.DataFrame(np.random.rand(20, 3) * 1e6, index=rng, columns=cols)
    print("cs_rank:\n", cs_rank(x).tail(2))
    print("ts_corr(x,y,10):\n", ts_corr(x, y, 10).tail(2))
    print("spread(cs_rank(x), cs_rank(y)):\n", spread(cs_rank(x), cs_rank(y)).tail(2))
    print("OK 算子自检通过")
