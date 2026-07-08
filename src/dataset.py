"""
数据装配:把 fetch_cjpy 落盘的长表 → date×code 宽表面板(panels)。

输出 Panels 对象:
  panels["close"]  -> DataFrame[date × code]  日频量价
  panels["vol"], panels["amount"], panels["high"] ...
  panels["PETTM"], panels["PBMRQ"], panels["换手率"] ... 基本面(前向填充到日频)

所有面板同 index(交易日)同 columns(股票),可直接喂给 operators 里的算子。
"""
from __future__ import annotations
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

# 量价里要用的字段(get_market_data 的列)
PRICE_FIELDS = ["open", "high", "low", "close", "vol", "amount", "lb", "wb"]
# 基本面字段(factors.parquet 的列,排除 date/code/name)
FUND_FIELDS = ["PETTM", "PBMRQ", "PSTTM", "PCFTTM", "流通市值", "总市值", "换手率"]


class Panels:
    def __init__(self, data: dict[str, pd.DataFrame]):
        self.data = data

    def __getitem__(self, k): return self.data[k]
    def __contains__(self, k): return k in self.data
    def keys(self): return self.data.keys()

    @property
    def dates(self): return next(iter(self.data.values())).index
    @property
    def codes(self): return next(iter(self.data.values())).columns


def _pivot(df: pd.DataFrame, field: str) -> pd.DataFrame:
    return df.pivot_table(index="date", columns="code", values=field).sort_index()


def load_panels() -> Panels:
    prices = pd.read_parquet(os.path.join(DATA, "prices.parquet"))
    factors = pd.read_parquet(os.path.join(DATA, "factors.parquet"))

    panels: dict[str, pd.DataFrame] = {}

    # 量价:日频网格
    for f in PRICE_FIELDS:
        if f in prices.columns:
            panels[f] = _pivot(prices, f)

    daily_index = panels["close"].index
    daily_cols = panels["close"].columns

    # 基本面:周频取样 → reindex 到日频 + 前向填充(PIT:用已知最新值)
    for f in FUND_FIELDS:
        if f in factors.columns:
            wide = _pivot(factors, f)
            wide = wide.reindex(index=daily_index.union(wide.index)).ffill()
            wide = wide.reindex(index=daily_index, columns=daily_cols)
            panels[f] = wide

    print(f"[panels] {len(panels)} 个字段; {len(daily_index)} 交易日 × {len(daily_cols)} 股票")
    print(f"[panels] 字段: {list(panels.keys())}")
    return Panels(panels)


def forward_return(panels: Panels, horizon: int = 5) -> pd.DataFrame:
    """未来 horizon 日收益(报告标签:未来5日收益)。用 close 后移避免前视。"""
    close = panels["close"]
    return close.shift(-horizon) / close - 1


if __name__ == "__main__":
    p = load_panels()
    print("\nclose 尾部:\n", p["close"].tail(2).iloc[:, :4])
    fr = forward_return(p, 5)
    print("\n未来5日收益尾部:\n", fr.tail(7).iloc[:, :4])
