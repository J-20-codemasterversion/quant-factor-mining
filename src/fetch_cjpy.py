"""
第1层 · 数据层:用 cjpy 取数 → 落盘成 parquet,供研究环境(Qlib/gplearn)读取。

跑在 cjpy 环境里:
    ~/.cjpy/venv/bin/python src/fetch_cjpy.py

产出(写到 ../data/):
    prices.parquet     日频量价长表  (date, code, open, high, low, close, vol, amount, ...)
    factors.parquet    基本面因子面板 (date, code, PETTM, PBMRQ, 换手率, 流通市值, ...)
    fin_<表名>.parquet  财务报表(含公告日,用于 PIT 对齐)
    meta.parquet       股票池 + 行业

注意:cjpy 没有指数成分股数据,这里先用"全市场抽样"跑通流程;
      待拿到中证500/沪深300 成分股(老师 / 同花顺)后,替换 build_universe()。
"""
from __future__ import annotations
import os
import time
import pandas as pd
import cjpy

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA, exist_ok=True)

# ---------------- 配置(先小规模跑通,之后放大) ----------------
START = "20240101"
END = "20251231"
UNIVERSE_SIZE = 60          # 抽样股票数;放大改这里(全市场 ~5600)
REBALANCE = "W"             # 因子面板取样频率:D/W/M(报告日频,测试用周频省时间)
EXCLUDE_BJ = True           # 先排除北交所(流动性/数据口径不同)

# 基本面因子(取自 cjpy 因子库的中文名)
FUNDAMENTAL_FACTORS = [
    "PETTM", "PBMRQ", "PSTTM", "PCFTTM",   # 估值
    "流通市值", "总市值", "换手率",          # 规模/流动性
]
# 财务报表(get_table_data;返回全历史,含公告日用于 PIT)
FIN_TABLES = ["主要财务指标", "合并利润表", "合并资产负债表", "合并现金流量表"]


def build_universe() -> list[str]:
    """股票池。当前:全市场抽样。TODO: 换成指数成分股。"""
    codes = cjpy.get_stocks()
    if EXCLUDE_BJ:
        codes = [c for c in codes if not c.startswith("BJ")]
    # 等距抽样,保证覆盖沪深不同板块,而不是只取前 N 个
    step = max(1, len(codes) // UNIVERSE_SIZE)
    sample = codes[::step][:UNIVERSE_SIZE]
    print(f"[universe] 全市场 {len(codes)} 只,抽样 {len(sample)} 只")
    return sample


def fetch_prices(codes: list[str]) -> pd.DataFrame:
    """日频量价长表。逐股取(get_market_data 是单证券接口),拼成长表。"""
    frames = []
    for i, code in enumerate(codes, 1):
        try:
            df = cjpy.get_market_data(code, START, END, cycle="day")
            if df is not None and len(df):
                frames.append(df)
        except Exception as e:
            print(f"  [price] {code} 失败: {str(e)[:80]}")
        if i % 10 == 0:
            print(f"  [price] {i}/{len(codes)}")
    out = pd.concat(frames, ignore_index=True)
    # 统一列名:时间->date, 代码->code
    out = out.rename(columns={"时间": "date", "代码": "code", "简称": "name"})
    out["date"] = pd.to_datetime(out["date"])
    print(f"[prices] {out.shape} 行,{out['code'].nunique()} 只股票")
    return out


def fetch_factor_panel(codes: list[str]) -> pd.DataFrame:
    """基本面因子面板:在取样日上,一次取多股多因子(get_factor_data 是横截面接口)。"""
    days = cjpy.get_trading_days(START, END, cycle=REBALANCE)
    print(f"[factors] 取样日 {len(days)} 个 × {len(codes)} 股 × {len(FUNDAMENTAL_FACTORS)} 因子")
    df = cjpy.get_factor_data(code=codes, date=days, factors=FUNDAMENTAL_FACTORS)
    # get_factor_data 返回列: 截止日 / 代码 / 名称 / <因子...>
    df = df.rename(columns={"截止日": "date", "代码": "code", "名称": "name"})
    df["date"] = pd.to_datetime(df["date"].astype(str))
    print(f"[factors] {df.shape}; 列: {df.columns.tolist()}")
    return df


def fetch_financials(codes: list[str]) -> dict[str, pd.DataFrame]:
    """三大报表 + 主要财务指标。返回全历史(含公告日),PIT 对齐在研究环境里做。"""
    result = {}
    for table in FIN_TABLES:
        frames = []
        for i, code in enumerate(codes, 1):
            try:
                df = cjpy.get_table_data(code, table)
                if df is not None and len(df):
                    df["__code"] = code
                    frames.append(df)
            except Exception as e:
                print(f"  [{table}] {code} 失败: {str(e)[:60]}")
        if frames:
            out = pd.concat(frames, ignore_index=True)
            result[table] = out
            print(f"[fin] {table}: {out.shape}")
    return result


def main():
    t0 = time.time()
    codes = build_universe()
    pd.DataFrame({"code": codes}).to_parquet(os.path.join(DATA, "meta.parquet"))

    prices = fetch_prices(codes)
    prices.to_parquet(os.path.join(DATA, "prices.parquet"))

    factors = fetch_factor_panel(codes)
    factors.to_parquet(os.path.join(DATA, "factors.parquet"))

    fins = fetch_financials(codes)
    for table, df in fins.items():
        safe = table.replace("/", "_")
        df.to_parquet(os.path.join(DATA, f"fin_{safe}.parquet"))

    print(f"\n[done] 全部落盘到 {os.path.abspath(DATA)},用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
