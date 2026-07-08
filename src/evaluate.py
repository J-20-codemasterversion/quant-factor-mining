"""
第4层 · 评估层:因子有效性评估(对应报告"多维评估")。

核心指标:
  IC / RankIC  : 因子与未来收益的横截面相关(报告主指标)
  ICIR         : IC 均值 / IC 标准差(稳定性)
  分组收益      : 按因子分位分组的未来收益单调性
  覆盖度 / 换手  : 报告评估层另两个维度

alphalens 用于出完整 tear sheet(IC 衰减、分位收益、换手图)。
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def rank_ic(factor: pd.DataFrame, fwd_ret: pd.DataFrame, method: str = "spearman") -> pd.Series:
    """逐日横截面 RankIC 序列。factor/fwd_ret 都是 date×code 宽表。"""
    f, r = factor.align(fwd_ret, join="inner")
    ic = {}
    for dt in f.index:
        a, b = f.loc[dt], r.loc[dt]
        mask = a.notna() & b.notna()
        if mask.sum() >= 5:
            ic[dt] = a[mask].corr(b[mask], method=method)
    return pd.Series(ic).sort_index()


def ic_summary(ic: pd.Series) -> dict:
    ic = ic.dropna()
    n = len(ic)
    mean, std = ic.mean(), ic.std()
    return {
        "IC均值": round(mean, 4),
        "IC标准差": round(std, 4),
        "ICIR": round(mean / std, 4) if std > 0 else np.nan,
        "IC>0占比": round((ic > 0).mean(), 3),
        "t统计量": round(mean / std * np.sqrt(n), 2) if std > 0 else np.nan,
        "期数": n,
    }


def quantile_returns(factor: pd.DataFrame, fwd_ret: pd.DataFrame, q: int = 5) -> pd.Series:
    """按因子分 q 组,每组平均未来收益(看单调性 + 多空收益)。"""
    f, r = factor.align(fwd_ret, join="inner")
    rows = []
    for dt in f.index:
        a, b = f.loc[dt], r.loc[dt]
        mask = a.notna() & b.notna()
        if mask.sum() < q * 2:
            continue
        grp = pd.qcut(a[mask].rank(method="first"), q, labels=False)
        rows.append(b[mask].groupby(grp).mean())
    if not rows:
        return pd.Series(dtype=float)
    out = pd.DataFrame(rows).mean()
    out.index = [f"Q{i+1}" for i in out.index]
    return out


def coverage(factor: pd.DataFrame) -> float:
    """覆盖度:平均每日有效值占比。"""
    return float(factor.notna().mean(axis=1).mean())


def evaluate(factor: pd.DataFrame, fwd_ret: pd.DataFrame, q: int = 5) -> dict:
    """一站式评估,返回报告关心的多维指标。"""
    ic = rank_ic(factor, fwd_ret)
    summ = ic_summary(ic)
    qr = quantile_returns(factor, fwd_ret, q)
    summ["覆盖度"] = round(coverage(factor), 3)
    if len(qr) >= 2:
        summ["多空收益(Q5-Q1)"] = round(qr.iloc[-1] - qr.iloc[0], 4)
    return {"summary": summ, "ic_series": ic, "quantile_returns": qr}


def to_alphalens(factor: pd.DataFrame, price: pd.DataFrame):
    """转 alphalens 输入:factor 为 MultiIndex(date,asset) Series;price 为 date×asset。"""
    from alphalens.utils import get_clean_factor_and_forward_returns
    factor_stacked = factor.stack()
    factor_stacked.index = factor_stacked.index.set_names(["date", "asset"])
    return get_clean_factor_and_forward_returns(
        factor_stacked, price, quantiles=5, periods=(1, 5, 10), max_loss=0.5
    )
