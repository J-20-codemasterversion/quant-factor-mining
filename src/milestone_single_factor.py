"""
里程碑:打通 取数 → 算因子 → 评估 整条链(对应报告"量价×基本面"融合思想)。

手工构造一个混合因子并评估:
  价值锚(基本面)  : 低估值 → cs_rank(-PBMRQ)
  定价确认(量价)  : 短期反转 + 低换手 → cs_rank(-ts_pct(close,5)) , cs_rank(-换手率)
  融合           : 用报告的 spread / geom_mean 算子把两端组合

跑:
  ~/quant-factor-mining/venv/bin/python src/milestone_single_factor.py
"""
from __future__ import annotations
import pandas as pd
from dataset import load_panels, forward_return
import operators as op
from evaluate import evaluate


def build_factors(P):
    close = P["close"]
    f = {}

    # 单边基准(对照):看每条腿单独的 IC
    f["纯价值_低PB"] = op.cs_rank(-P["PBMRQ"])
    f["纯反转_5日"] = op.cs_rank(-op.ts_pct(close, 5))
    f["纯低换手"] = op.cs_rank(-P["换手率"])

    # 量价×基本面融合(报告核心)
    value = op.cs_rank(-P["PBMRQ"])                      # 基本面:便宜
    reversal = op.cs_rank(-op.ts_pct(close, 5))          # 量价:短期超跌
    stability = op.cs_rank(-P["换手率"])                  # 量价:低换手稳定

    # 融合1:价值 × 反转 的几何平均(两端共同强才高)
    f["价值×反转_geom"] = op.geom_mean(value, reversal)
    # 融合2:价值与"拥挤度"的差异(便宜且不拥挤)
    f["价值−拥挤_spread"] = op.spread(value, op.cs_rank(P["换手率"]))
    # 融合3:三腿等权
    f["价值+反转+稳定"] = (value + reversal + stability) / 3
    return f


def main():
    P = load_panels()
    fwd = forward_return(P, horizon=5)

    factors = build_factors(P)
    rows = []
    for name, fac in factors.items():
        res = evaluate(fac, fwd, q=5)
        s = res["summary"]
        s["因子"] = name
        rows.append(s)
        print(f"\n=== {name} ===")
        print("  ", s)
        print("   分组未来5日收益:", {k: round(v, 4) for k, v in res["quantile_returns"].items()})

    print("\n\n========== 汇总(按 |ICIR| 排序)==========")
    summary = pd.DataFrame(rows).set_index("因子")
    summary = summary.reindex(summary["ICIR"].abs().sort_values(ascending=False).index)
    print(summary.to_string())


if __name__ == "__main__":
    main()
