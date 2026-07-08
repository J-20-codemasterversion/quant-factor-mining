"""
第5层 · 组合回测:把"因子打分"变成"真金白银的净值曲线"(报告 组合绩效)。

回测逻辑(简单诚实版,无前视):
  每 HOLD 天调仓一次(不重叠) →
  按因子分数排序,买最高的 top% 一篮子(等权),可选做空最低的 bottom% →
  记录每期收益 → 串成净值曲线 →
  算 年化收益 / 年化波动 / 夏普 / 最大回撤 / 胜率
  基准 = 等权持有全部股票

实盘用法见 today_picks():对最新一天打分排序,输出"现在该买哪些"。

跑:
  ~/quant-factor-mining/venv/bin/python src/backtest.py 市净率与波动率负相关
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from dataset import load_panels

LIB = os.path.join(os.path.dirname(__file__), "..", "factor_lib")
HOLD = 5          # 持有/调仓周期(天),与因子标签的未来5日一致
TOPQ = 0.2        # 买分数最高的 20%
ANN = 252 / HOLD  # 年化换算(一年约 252 交易日)


def load_factor(name: str) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(LIB, f"factor_{name}.parquet"))


def metrics(period_ret: pd.Series) -> dict:
    """把每期收益序列 → 绩效指标。"""
    eq = (1 + period_ret).cumprod()
    ann_ret = eq.iloc[-1] ** (ANN / len(period_ret)) - 1
    ann_vol = period_ret.std() * np.sqrt(ANN)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return {
        "年化收益": round(ann_ret, 4),
        "年化波动": round(ann_vol, 4),
        "夏普": round(sharpe, 2),
        "最大回撤": round(dd, 4),
        "胜率": round((period_ret > 0).mean(), 3),
        "期数": len(period_ret),
    }


def backtest(factor: pd.DataFrame, close: pd.DataFrame,
             topq: float = TOPQ, hold: int = HOLD, long_short: bool = True):
    """返回 (多头净值, 多空净值, 基准净值, 指标dict)。"""
    dates = close.index
    rebal = dates[::hold]                       # 不重叠调仓日
    long_r, ls_r, bench_r = [], [], []
    kept_dates = []
    for i in range(len(rebal) - 1):
        t, t1 = rebal[i], rebal[i + 1]
        f = factor.loc[t]
        # 持有期收益 = t 到 t1 的价格变化
        ret = (close.loc[t1] / close.loc[t] - 1)
        m = f.notna() & ret.notna()
        if m.sum() < 10:
            continue
        f, ret = f[m], ret[m]
        n = max(1, int(len(f) * topq))
        top = ret[f.nlargest(n).index].mean()          # 买分数最高的一篮子
        bot = ret[f.nsmallest(n).index].mean()         # 分数最低的一篮子
        long_r.append(top)
        ls_r.append(top - bot)                          # 多空
        bench_r.append(ret.mean())                      # 等权全市场
        kept_dates.append(t1)
    long_r = pd.Series(long_r, index=kept_dates)
    ls_r = pd.Series(ls_r, index=kept_dates)
    bench_r = pd.Series(bench_r, index=kept_dates)
    return {
        "多头": ((1 + long_r).cumprod(), metrics(long_r)),
        "多空": ((1 + ls_r).cumprod(), metrics(ls_r)),
        "基准(等权)": ((1 + bench_r).cumprod(), metrics(bench_r)),
    }


def today_picks(factor: pd.DataFrame, P, topq: float = TOPQ, n_show: int = 15):
    """实盘用法:用最新一天的因子分数,输出'现在该买哪些'。"""
    last = factor.dropna(how="all").index[-1]
    scores = factor.loc[last].dropna().sort_values(ascending=False)
    n = max(1, int(len(scores) * topq))
    picks = scores.head(n)
    names = P["close"].columns  # 仅代码;如需简称可从 prices 读
    print(f"\n最新调仓日 {last.date()} · 建议买入前 {len(picks)} 只(因子分数最高):")
    print(picks.head(n_show).round(3).to_string())
    return picks


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "市净率与波动率负相关"
    P = load_panels()
    close = P["close"]
    factor = load_factor(name)

    print(f"========== 回测因子:{name} ==========")
    res = backtest(factor, close)
    for leg, (eq, m) in res.items():
        print(f"\n[{leg}]  末期净值={eq.iloc[-1]:.3f}")
        print("   ", m)

    # 存净值曲线
    res_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(res_dir, exist_ok=True)
    curve = pd.DataFrame({leg: eq for leg, (eq, _) in res.items()})
    curve.to_csv(os.path.join(res_dir, f"backtest_{name}.csv"))
    print(f"\n净值曲线已存: results/backtest_{name}.csv")

    today_picks(factor, P)


if __name__ == "__main__":
    main()
